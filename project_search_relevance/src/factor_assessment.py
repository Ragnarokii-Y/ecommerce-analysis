"""Compare candidate factor blocks on fixed ESCI train and validation splits."""

import argparse
import json
from pathlib import Path

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .feature_analysis import PAIR_COLUMNS, QUERY_GROUPS, load_analysis_data
from .features import read_configuration, temporary_path


GROUPS = (
    "title_alignment", "constraint_evidence", "field_evidence", "candidate_context",
)
K = 5
DISCOUNTS = 1 / np.log2(np.arange(2, K + 2))


def read_contract(project):
    models = project / "results/models"
    baseline = json.loads((models / "feature_columns.json").read_text(encoding="utf-8"))["full"]
    pool = json.loads((models / "factor_pool_columns.json").read_text(encoding="utf-8"))
    if pool.get("baseline", baseline) != baseline:
        raise ValueError("Factor pool declares a different baseline feature list.")
    groups = pool["groups"]
    if set(groups) != set(GROUPS) or any(not groups[name] for name in GROUPS):
        raise ValueError(f"Expected nonempty factor blocks {GROUPS}")
    groups = {name: groups[name] for name in GROUPS}
    columns = [*baseline, *(column for block in groups.values() for column in block)]
    if len(columns) != len(set(columns)) or set(columns) & set(PAIR_COLUMNS):
        raise ValueError("Feature names must be unique and exclude labels and identifiers.")
    return baseline, groups


def load_split(project, config, split, baseline, candidates):
    data = load_analysis_data(project, config, split, baseline).set_index("example_id")
    pool = pd.read_parquet(
        project / "data/processed/factor_pool" / f"factors_{split}.parquet",
        columns=["example_id", *candidates],
    ).set_index("example_id")
    if not pool.index.is_unique or not pool.index.difference(data.index).empty or len(pool) != len(data):
        raise ValueError(f"Candidate and baseline example_id sets differ in {split}.")
    data = data.join(pool[candidates].astype(np.float32, copy=False), validate="one_to_one")
    if np.isinf(data[[*baseline, *candidates]].to_numpy()).any():
        raise ValueError(f"Infinite factor values in {split}.")
    return data


def assess_individual_factors(train, validation, baseline, groups):
    train_target = train["y_true"].to_numpy()
    validation_target = validation["y_true"].to_numpy()
    validation_random_ap = float(validation_target.mean())
    base_values = train[baseline].to_numpy(dtype=np.float32, copy=True)
    base_medians = train[baseline].median().fillna(0).to_numpy(dtype=np.float32)
    np.copyto(base_values, base_medians, where=np.isnan(base_values))
    base_values -= base_values.mean(axis=0)
    base_norms = np.linalg.norm(base_values, axis=0)
    results = []
    for group, names in groups.items():
        for name in names:
            training = train[name].to_numpy()
            valid = validation[name].to_numpy()
            observed_train = training[~np.isnan(training)]
            observed_valid = valid[~np.isnan(valid)]
            median = float(np.median(observed_train)) if observed_train.size else 0.0
            train_score = np.where(np.isnan(training), median, training)
            val_score = np.where(np.isnan(valid), median, valid)
            rising = average_precision_score(train_target, train_score)
            falling = average_precision_score(train_target, -train_score)
            direction = 1 if rising >= falling else -1
            observed_ap = average_precision_score(validation_target, direction * val_score)

            centered = train_score - train_score.mean()
            norm_product = base_norms * np.linalg.norm(centered)
            correlations = np.divide(centered @ base_values, norm_product,
                                     out=np.zeros_like(base_norms), where=norm_product > 0)
            best = int(np.abs(correlations).argmax())
            results.append({
                "block": group,
                "factor": name,
                "train_observed_rate": observed_train.size / len(train_score),
                "validation_observed_rate": observed_valid.size / len(val_score),
                "train_nonzero_rate_observed": (float(np.count_nonzero(observed_train) / observed_train.size)
                                                if observed_train.size else np.nan),
                "validation_nonzero_rate_observed": (float(np.count_nonzero(observed_valid) / observed_valid.size)
                                                     if observed_valid.size else np.nan),
                "validation_distinct_observed": np.unique(observed_valid).size,
                "training_median": median,
                "score_sign_from_train": direction,
                "train_average_precision_e": max(rising, falling),
                "validation_average_precision_e": observed_ap,
                "validation_ap_lift_over_e_prevalence": observed_ap - validation_random_ap,
                "most_correlated_baseline_train": baseline[best] if correlations[best] else "",
                "abs_pearson_to_that_baseline_train": float(abs(correlations[best])),
            })
    return pd.DataFrame.from_records(results)


class ValidationRanking:
    """Compute deterministic ranking metrics on the same candidate pool."""

    def __init__(self, data):
        self.example_ids = data.index.to_numpy()
        self.labels = data["y_true"].to_numpy(dtype=np.int8)
        self.groups = data["query_group"].to_numpy()
        self.query, self.unique_queries = pd.factorize(data["query_id"], sort=True)
        self.query_count = len(self.unique_queries)
        self.candidates = np.bincount(self.query)
        self.positives = np.bincount(self.query, weights=self.labels)
        self.ideal = np.r_[0.0, DISCOUNTS.cumsum()][np.minimum(self.positives, K).astype(int)]
        first = data.drop_duplicates("query_id").set_index("query_id")
        self.query_groups = first.loc[self.unique_queries, "query_group"].to_numpy()

    def score(self, scores):
        if not np.isfinite(scores).all():
            raise ValueError("Missing or nonfinite validation predictions.")
        order = np.lexsort((self.example_ids, -scores, self.query))
        ordered_queries = self.query[order]
        starts = np.r_[True, ordered_queries[1:] != ordered_queries[:-1]]
        positions = np.arange(order.size)
        rank = positions - np.maximum.accumulate(np.where(starts, positions, 0))
        chosen = rank < K
        hit = self.labels[order[chosen]]
        top_query = ordered_queries[chosen]
        hits = np.bincount(top_query, weights=hit, minlength=self.query_count)
        dcg = np.bincount(top_query, weights=hit * DISCOUNTS[rank[chosen]], minlength=self.query_count)
        ndcg = np.divide(dcg, self.ideal, out=np.zeros_like(dcg), where=self.ideal > 0)
        return hits, ndcg

    def summaries(self, scores, hits, ndcg):
        for group in ("overall", *QUERY_GROUPS):
            queries = (np.ones(self.query_count, dtype=bool) if group == "overall"
                       else self.query_groups == group)
            if not queries.any():
                continue
            pairs = queries[self.query]
            labels = self.labels[pairs]
            positives = int(labels.sum())
            ap = (average_precision_score(labels, scores[pairs])
                  if 0 < positives < labels.size else np.nan)
            yield {
                "query_group": group,
                "query_count": int(queries.sum()),
                "query_without_e_count": int((self.positives[queries] == 0).sum()),
                "pair_count": int(pairs.sum()),
                "e_count": positives,
                "e_prevalence": float(labels.mean()),
                "average_precision_e": ap,
                "precision_at_5_e": hits[queries].sum() / np.minimum(self.candidates[queries], K).sum(),
                "ndcg_at_5_e": ndcg[queries].mean(),
            }


def model_instances(seed, jobs, trees):
    return {
        "logistic_regression": lambda: make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=1, solver="lbfgs", max_iter=500),
        ),
        "lightgbm": lambda: LGBMClassifier(
            n_estimators=trees, learning_rate=0.08, num_leaves=31, min_child_samples=40,
            n_jobs=jobs, random_state=seed, verbosity=-1, deterministic=True, force_col_wise=True,
        ),
    }


def importance_records(model_name, model, variant, features):
    if model_name == "logistic_regression":
        values = model.named_steps["logisticregression"].coef_.ravel()
        method = "standardized_lr_coefficient"
    else:
        values = model.booster_.feature_importance(importance_type="gain")
        method = "lightgbm_split_gain"
    return [{"model": model_name, "variant": variant, "factor": name,
             "importance_type": method, "importance": value}
            for name, value in zip(features, values, strict=True)]


def paired_intervals(outcomes, ranking, seed, n_resamples, comparisons=None):
    """Bootstrap query clusters for ranking-score deltas, with aligned resampling."""
    top_slots = np.minimum(ranking.candidates, K)
    if comparisons is None:
        comparisons = (
            ("pair_features", "baseline_28"),
            ("all_factors", "baseline_28"),
            ("all_factors", "pair_features"),
        )
    results = []
    for model_name, runs in outcomes.items():
        for new, base in comparisons:
            delta_hits = runs[new][0] - runs[base][0]
            delta_ndcg = runs[new][1] - runs[base][1]
            rng = np.random.default_rng(seed)
            batches = []
            for start in range(0, n_resamples, 100):
                index = rng.integers(ranking.query_count, size=(min(100, n_resamples - start),
                                                                ranking.query_count))
                boot_p5 = delta_hits[index].sum(axis=1) / top_slots[index].sum(axis=1)
                boot_ndcg = delta_ndcg[index].mean(axis=1)
                batches.append(np.column_stack([boot_p5, boot_ndcg]))
            low, high = np.quantile(np.concatenate(batches), [0.025, 0.975], axis=0)
            for i, (metric, delta) in enumerate((
                ("precision_at_5_e", delta_hits.sum() / top_slots.sum()),
                ("ndcg_at_5_e", delta_ndcg.mean()),
            )):
                results.append({
                    "model": model_name, "variant": new, "reference": base, "metric": metric,
                    "delta": delta, "ci95_low": low[i], "ci95_high": high[i],
                    "query_count": ranking.query_count, "resamples": n_resamples,
                })
    return pd.DataFrame.from_records(results)


def assess_models(train, validation, baseline, groups, seed, jobs, trees, resamples):
    if not train.index.intersection(validation.index).empty:
        raise ValueError("Training and validation share example_ids.")
    if set(train["query_id"]) & set(validation["query_id"]):
        raise ValueError("Training and validation share query_ids.")
    if train["y_true"].nunique() != 2 or validation["y_true"].nunique() != 2:
        raise ValueError("Both datasets must contain E and non-E pairs.")

    pair_features = [column for block in GROUPS[:-1] for column in groups[block]]
    variants = {
        "baseline_28": baseline,
        **{f"plus_{block}": [*baseline, *columns] for block, columns in groups.items()},
        "pair_features": [*baseline, *pair_features],
        "all_factors": [*baseline, *pair_features, *groups["candidate_context"]],
    }
    ranking = ValidationRanking(validation)
    rows, importance = [], []
    outcomes = {}
    for model_name, make_model in model_instances(seed, jobs, trees).items():
        outcomes[model_name] = runs = {}
        for variant, names in variants.items():
            model = make_model()
            with threadpool_limits(limits=jobs, user_api="blas"):
                model.fit(train[names], train["y_true"])
                scores = model.predict_proba(validation[names])[:, 1]
            hits, ndcg = ranking.score(scores)
            runs[variant] = (hits, ndcg)
            for metrics in ranking.summaries(scores, hits, ndcg):
                rows.append({"model": model_name, "variant": variant,
                             "feature_count": len(names), **metrics})
            if variant in ("pair_features", "all_factors"):
                importance.extend(importance_records(model_name, model, variant, names))
            print(f"{model_name} {variant} complete ({len(names)} features).", flush=True)
    metrics = pd.DataFrame.from_records(rows)
    overall = metrics.loc[metrics["query_group"] == "overall"]
    groupwise = metrics.loc[metrics["query_group"] != "overall"]
    confidence = paired_intervals(outcomes, ranking, seed, resamples)
    return overall, groupwise, confidence, pd.DataFrame.from_records(importance)


def execute(config_path, jobs, trees, resamples):
    project, config = read_configuration(config_path)
    baseline, groups = read_contract(project)
    candidates = [column for names in groups.values() for column in names]
    train = load_split(project, config, "train", baseline, candidates)
    validation = load_split(project, config, "validation", baseline, candidates)
    print(f"Train {len(train):,}, validation {len(validation):,}, "
          f"{len(candidates)} candidate factors.", flush=True)
    with threadpool_limits(limits=jobs, user_api="blas"):
        diagnostics = assess_individual_factors(train, validation, baseline, groups)
    overall, segments, intervals, importance = assess_models(
        train, validation, baseline, groups, config["split"]["seed"], jobs, trees, resamples,
    )
    output = project / "results/tables/factor_pool"
    for name, table in {
        "factor_diagnostics_validation.csv": diagnostics,
        "block_assessment_validation.csv": overall,
        "block_assessment_validation_groups.csv": segments,
        "ranking_delta_bootstrap_validation.csv": intervals,
        "model_importance_validation.csv": importance,
    }.items():
        target = output / name
        pending = temporary_path(target)
        try:
            table.to_csv(pending, index=False, float_format="%.8f", encoding="utf-8")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)
        print(f"Wrote {target.relative_to(project)} ({len(table):,} rows).", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--trees", type=int, default=140)
    parser.add_argument("--bootstrap-resamples", type=int, default=1000)
    args = parser.parse_args()
    if min(args.jobs, args.trees, args.bootstrap_resamples) < 1:
        parser.error("Thread, tree and bootstrap counts must be positive.")
    execute(args.config, args.jobs, args.trees, args.bootstrap_resamples)


if __name__ == "__main__":
    main()
