"""Training diagnostics and validation comparisons for the second factor pool."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .factor_assessment import (
    GROUPS as PRIOR_GROUPS,
    K,
    ValidationRanking,
    assess_individual_factors,
    importance_records,
    load_split,
    model_instances,
    paired_intervals,
    read_contract,
)
from .feature_analysis import PAIR_COLUMNS, QUERY_GROUPS
from .features import read_configuration, temporary_path


NEW_GROUPS = ("product_roles", "catalog_affinity", "peer_consensus")
BASE_VARIANT = "baseline_56"


def load_prior_contract(project):
    baseline, groups = read_contract(project)
    additions = [column for name in PRIOR_GROUPS[:-1] for column in groups[name]]
    prior = [*baseline, *additions]
    if len(prior) != 56:
        raise ValueError(f"Expected the original 56 pair-level features, got {len(prior)}.")
    return baseline, additions


def load_new_contract(project, prior):
    path = project / "results/models/factor_pool_round2_columns.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("baseline", prior) != prior:
        raise ValueError(f"Round-two baseline must be the ordered original 56 features in {path}.")
    groups = result["groups"]
    if set(groups) != set(NEW_GROUPS) or any(not groups[group] for group in NEW_GROUPS):
        raise ValueError(f"Expected nonempty groups {NEW_GROUPS} in {path}.")
    ordered = {name: groups[name] for name in NEW_GROUPS}
    new = [column for columns in ordered.values() for column in columns]
    if len(new) != len(set(new)) or set(new) & set([*prior, *PAIR_COLUMNS, "query_group"]):
        raise ValueError(f"Features must have unique names and exclude base features and metadata in {path}.")
    return ordered


def append_round2(project, split, prior_data, columns):
    path = project / "data/processed/factor_pool_round2" / f"factors_{split}.parquet"
    factors = pd.read_parquet(path, columns=["example_id", *columns]).set_index("example_id")
    if (not factors.index.is_unique or len(factors) != len(prior_data)
            or not factors.index.difference(prior_data.index).empty):
        raise ValueError(f"New factor and baseline example_id sets differ in {split}.")
    values = factors[columns].astype(np.float32, copy=False)
    if np.isinf(values.to_numpy()).any():
        raise ValueError(f"Found infinite values in {path}.")
    return prior_data.join(values, validate="one_to_one")


def score_positions(ranking, scores):
    if not np.isfinite(scores).all():
        raise ValueError("A training diagnostic score was missing or nonfinite.")
    order = np.lexsort((ranking.example_ids, -scores, ranking.query))
    queries = ranking.query[order]
    positions = np.arange(order.size)
    starts = np.r_[True, queries[1:] != queries[:-1]]
    within = 1 + positions - np.maximum.accumulate(np.where(starts, positions, 0))
    restored = np.empty(order.size, dtype=np.int32)
    restored[order] = within
    return restored


def ratio(numerator, denominator):
    return float(numerator / denominator) if denominator else np.nan


def training_headroom(ranking, top, labels):
    actual = np.bincount(ranking.query[top], weights=ranking.labels[top], minlength=ranking.query_count)
    slots = np.minimum(ranking.candidates, K)
    ceiling = np.minimum(ranking.positives, slots)
    candidate_shortfall = slots - ceiling
    ranking_shortfall = ceiling - actual
    if (ranking_shortfall < 0).any():
        raise ValueError("Observed exact matches exceed the candidate ceiling.")
    results = []
    for group in ("overall", *QUERY_GROUPS):
        selected = (np.ones(ranking.query_count, dtype=bool) if group == "overall"
                    else ranking.query_groups == group)
        if not selected.any():
            continue
        selected_rows = selected[ranking.query]
        possible = int(ceiling[selected].sum())
        observed = int(actual[selected].sum())
        total_slots = int(slots[selected].sum())
        missing = int(candidate_shortfall[selected].sum())
        missed = int(ranking_shortfall[selected].sum())
        record = {
            "query_group": group,
            "query_count": int(selected.sum()),
            "pair_count": int(selected_rows.sum()),
            "queries_without_candidate_e": int((ranking.positives[selected] == 0).sum()),
            "top5_slots": total_slots,
            "observed_top5_e": observed,
            "candidate_e_ceiling_top5": possible,
            "unfillable_top5_e_slots": missing,
            "avoidable_top5_e_slots": missed,
            "bm25_precision_at_5_e": ratio(observed, total_slots),
            "candidate_e_ceiling_precision_at_5": ratio(possible, total_slots),
            "unfillable_share_of_non_e_slots": ratio(missing, total_slots - observed),
            "avoidable_share_of_non_e_slots": ratio(missed, total_slots - observed),
        }
        for label in ("S", "C", "I"):
            record[f"top5_{label.lower()}_count"] = int(np.count_nonzero(top & selected_rows & (labels == label)))
        results.append(record)
    return pd.DataFrame.from_records(results)


def training_slices(train, ranking, lexical_rank, semantic_rank, labels):
    top = lexical_rank <= K
    title_agreement = semantic_rank <= K
    definitions = [
        ("ranking_agreement", "both_bm25_and_semantic_top5", top & title_agreement),
        ("ranking_agreement", "bm25_top5_only", top & ~title_agreement),
        ("ranking_agreement", "semantic_top5_only", ~top & title_agreement),
        ("ranking_agreement", "neither_top5", ~top & ~title_agreement),
        ("role_or_constraint", "device_query_accessory_title", train["device_intent_accessory_title"].eq(1)),
        ("role_or_constraint", "accessory_query_device_title", train["accessory_intent_device_title"].eq(1)),
        ("role_or_constraint", "device_version_conflict", train["device_version_conflict"].eq(1)),
        ("role_or_constraint", "unit_conflict", train["unit_conflict_rate"].gt(0)),
        ("role_or_constraint", "negated_requirement_included", train["title_explicitly_includes_query_exclusion"].eq(1)),
        ("field_evidence", "body_phrase_without_title_phrase",
         train["body_exact_query_phrase"].eq(1) & train["title_query_phrase_hit"].eq(0)),
        ("field_evidence", "title_only_phrase",
         train["title_query_phrase_hit"].eq(1) & train["body_exact_query_phrase"].eq(0)),
        ("reference", "all_training_pairs", np.ones(len(train), dtype=bool)),
    ]
    return summarize_training_slices(ranking, top, labels, definitions)


def summarize_training_slices(ranking, top, labels, definitions):
    all_top_non_e = int(np.count_nonzero(top & (labels != "E")))
    result = []
    for family, name, is_present in definitions:
        mask = np.asarray(is_present, dtype=bool)
        first_five = top & mask
        possible = int(mask.sum())
        head_size = int(first_five.sum())
        non_e_count = int(np.count_nonzero(first_five & (labels != "E")))
        record = {
            "slice_family": family,
            "slice": name,
            "query_count": np.unique(ranking.query[mask]).size,
            "pair_count": possible,
            "candidate_e_rate": ratio(np.count_nonzero(mask & (labels == "E")), possible),
            "bm25_top5_pair_count": head_size,
            "bm25_top5_non_e_count": non_e_count,
            "bm25_top5_non_e_rate": ratio(non_e_count, head_size),
            "share_of_bm25_top5_non_e": ratio(non_e_count, all_top_non_e),
        }
        for label in ("S", "C", "I"):
            record[f"top5_{label.lower()}_count"] = int(np.count_nonzero(first_five & (labels == label)))
        result.append(record)
    return pd.DataFrame.from_records(result)


def new_signal_definitions(train):
    role = train["title_has_role_clause"].eq(1) & train["query_has_role_clause"].eq(0)
    tail = train["query_main_in_title_reference_only_idf"].gt(0)
    main = train["query_main_in_title_main_idf"].gt(0)
    known_partial = train["query_coverage"].lt(1) & train["catalog_query_vocab_coverage"].eq(1)
    catalog_supported = train["catalog_unmatched_query_supported_rate"].gt(0)
    peer_lexical = train["peer_bm25_anchor_mean_similarity"].ge(0.20)
    peer_semantic = train["peer_semantic_anchor_mean_similarity"].ge(0.20)
    return [
        ("product_roles", "bare_query_title_only_reference_match", role & tail & ~main),
        ("product_roles", "bare_query_title_main_match", role & main),
        ("catalog_affinity", "partial_exact_overlap_catalog_support", known_partial & catalog_supported),
        ("catalog_affinity", "partial_exact_overlap_no_catalog_support", known_partial & ~catalog_supported),
        ("peer_consensus", "both_anchor_similarities_at_least_0_20", peer_lexical & peer_semantic),
        ("peer_consensus", "only_one_anchor_similarity_at_least_0_20", peer_lexical ^ peer_semantic),
        ("peer_consensus", "neither_anchor_similarity_at_least_0_20", ~peer_lexical & ~peer_semantic),
        ("reference", "all_training_pairs", np.ones(len(train), dtype=bool)),
    ]


def assess_training_candidates(train, new_signals=False):
    ranking = ValidationRanking(train)
    lexical_rank = score_positions(ranking, train["bm25_score"].to_numpy())
    labels = train["esci_label"].to_numpy()
    if new_signals:
        return {"training_new_signal_slices.csv": summarize_training_slices(
            ranking, lexical_rank <= K, labels, new_signal_definitions(train),
        )}
    semantic_rank = score_positions(ranking, train["semantic_q_title"].to_numpy())
    return {
        "training_candidate_headroom.csv": training_headroom(ranking, lexical_rank <= K, labels),
        "training_top5_diagnostic_slices.csv": training_slices(train, ranking, lexical_rank, semantic_rank, labels),
    }


def evaluate_models(train, validation, prior, groups, seed, jobs, trees, resamples):
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Train and validation share example IDs.")
    if not set(train["query_id"]).isdisjoint(validation["query_id"]):
        raise ValueError("Train and validation share query IDs.")
    if train["y_true"].nunique() != 2 or validation["y_true"].nunique() != 2:
        raise ValueError("Both splits must have examples of E and non-E.")
    pair = [*prior, *groups["product_roles"], *groups["catalog_affinity"]]
    variants = {
        BASE_VARIANT: prior,
        **{f"plus_{name}": [*prior, *values] for name, values in groups.items()},
        "pair_features": pair,
        "all_factors": [*pair, *groups["peer_consensus"]],
    }
    ranking = ValidationRanking(validation)
    records, importance = [], []
    outcomes = {}
    for model_name, make_model in model_instances(seed, jobs, trees).items():
        outcomes[model_name] = model_outputs = {}
        for variant, columns in variants.items():
            model = make_model()
            with threadpool_limits(limits=jobs, user_api="blas"):
                model.fit(train[columns], train["y_true"])
                scores = model.predict_proba(validation[columns])[:, 1]
            hits, ndcg = ranking.score(scores)
            model_outputs[variant] = (hits, ndcg)
            records.extend(
                {"model": model_name, "variant": variant, "feature_count": len(columns), **record}
                for record in ranking.summaries(scores, hits, ndcg)
            )
            if variant in ("pair_features", "all_factors"):
                importance.extend(importance_records(model_name, model, variant, columns))
            print(f"{model_name} {variant} complete ({len(columns)} features).", flush=True)
    results = pd.DataFrame.from_records(records)
    overall = results["query_group"].eq("overall")
    comparisons = tuple((variant, BASE_VARIANT) for variant in variants if variant != BASE_VARIANT)
    comparisons += (("all_factors", "pair_features"),)
    intervals = paired_intervals(outcomes, ranking, seed, resamples, comparisons=comparisons)
    return {
        "block_assessment_validation.csv": results.loc[overall],
        "block_assessment_validation_groups.csv": results.loc[~overall],
        "ranking_delta_bootstrap_validation.csv": intervals,
        "model_importance_validation.csv": pd.DataFrame.from_records(importance),
    }


def execute(config_path, stage, jobs, trees, resamples):
    project, config = read_configuration(config_path)
    baseline, old_additions = load_prior_contract(project)
    prior = [*baseline, *old_additions]
    train = load_split(project, config, "train", baseline, old_additions)
    if stage == "eda":
        outputs = assess_training_candidates(train)
    elif stage == "eda-factors":
        groups = load_new_contract(project, prior)
        columns = [column for names in groups.values() for column in names]
        train = append_round2(project, "train", train, columns)
        outputs = assess_training_candidates(train, new_signals=True)
    else:
        groups = load_new_contract(project, prior)
        columns = [column for names in groups.values() for column in names]
        train = append_round2(project, "train", train, columns)
        validation_prior = load_split(project, config, "validation", baseline, old_additions)
        validation = append_round2(project, "validation", validation_prior, columns)
        del validation_prior
        print(f"Train {len(train):,}, validation {len(validation):,}, "
              f"{len(prior)} baseline features, {len(columns)} new factors.", flush=True)
        with threadpool_limits(limits=jobs, user_api="blas"):
            diagnostics = assess_individual_factors(train, validation, prior, groups)
        outputs = evaluate_models(train, validation, prior, groups, config["split"]["seed"], jobs, trees, resamples)
        outputs["factor_diagnostics_validation.csv"] = diagnostics
    folder = project / "results/tables/factor_pool_round2"
    for name, table in outputs.items():
        destination = folder / name
        pending = temporary_path(destination)
        try:
            table.to_csv(pending, index=False, float_format="%.8f", encoding="utf-8")
            pending.replace(destination)
        finally:
            pending.unlink(missing_ok=True)
        print(f"Wrote {destination.relative_to(project)} ({len(table):,} rows).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--stage", required=True, choices=["eda", "eda-factors", "ablation"])
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--trees", type=int, default=140)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    options = parser.parse_args()
    if min(options.jobs, options.trees, options.bootstrap_resamples) < 1:
        parser.error("Thread, tree and bootstrap counts must be positive.")
    execute(options.config, options.stage, options.jobs, options.trees, options.bootstrap_resamples)


if __name__ == "__main__":
    main()
