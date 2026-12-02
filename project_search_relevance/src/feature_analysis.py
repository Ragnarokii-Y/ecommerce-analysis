"""Train-only query diagnostics and validation-only feature ablation for E vs non-E."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


PAIR_COLUMNS = ["example_id", "query_id", "split", "esci_label", "y_true"]
GROUP_COLUMNS = ["has_negation", "query_len"]
QUERY_GROUPS = ["negation", "long_8_plus", "single_token", "other"]
FEATURE_GROUPS = ["lexical", "query_constraints", "semantic_evidence"]
TOP_K = 5


def load_analysis_data(project, config, split, columns):
    pairs_path = project / config["data"][f"pairs_{split}"]
    feature_path = project / "data" / "processed" / f"features_{split}.parquet"
    pairs = pd.read_parquet(pairs_path, columns=PAIR_COLUMNS)
    if pairs.empty or not pairs["split"].eq(split).all():
        raise ValueError(f"Expected nonempty {split} pairs in {pairs_path}")
    if pairs[["example_id", "query_id"]].isna().any().any():
        raise ValueError(f"Missing example_id or query_id in {pairs_path}")

    valid_labels = pairs["esci_label"].isin(["E", "S", "C", "I"])
    expected_target = pairs["esci_label"].eq("E").astype("int8")
    if not valid_labels.all() or not pairs["y_true"].eq(expected_target).fillna(False).all():
        raise ValueError(f"Expected E=1 and S/C/I=0 in {pairs_path}")

    required_features = list(dict.fromkeys([*GROUP_COLUMNS, *columns]))
    features = pd.read_parquet(feature_path, columns=["example_id", *required_features])
    if features["example_id"].isna().any():
        raise ValueError(f"Missing example_id in {feature_path}")
    joined = pairs.merge(features, on="example_id", how="outer", validate="one_to_one", indicator=True)
    if not joined["_merge"].eq("both").all():
        raise ValueError(f"Feature and pair example_id sets differ for {split}")

    group_values = joined[GROUP_COLUMNS]
    if group_values.isna().any().any():
        raise ValueError(f"Missing query-group inputs in {feature_path}")
    joined["query_group"] = np.select(
        [joined["has_negation"].eq(1), joined["query_len"].ge(8), joined["query_len"].eq(1)],
        QUERY_GROUPS[:3],
        default="other",
    )
    if joined[["query_id", "query_group"]].drop_duplicates()["query_id"].duplicated().any():
        raise ValueError(f"Inconsistent grouping feature values within a query in {feature_path}")
    return joined.drop(columns="_merge")


def top_results(rows, score):
    if not np.isfinite(rows[score]).all():
        raise ValueError(f"Missing or nonfinite score in {score}")
    columns = ["example_id", "query_id", "query_group", "esci_label", "y_true", score]
    ordered = rows[columns].sort_values(["query_id", score, "example_id"], ascending=[True, False, True])
    return ordered.groupby("query_id", sort=False).head(TOP_K)


def query_segments(rows):
    yield "overall", rows
    for group in QUERY_GROUPS:
        yield group, rows.loc[rows["query_group"].eq(group)]


def ratio(numerator, denominator):
    return numerator / denominator if denominator else np.nan


def eda_table(train):
    top = top_results(train, "bm25_score")
    total_top_non_e = int(top["y_true"].eq(0).sum())
    total_queries = train["query_id"].nunique()
    records = []
    for (group, pairs), (_, top_pairs) in zip(query_segments(train), query_segments(top), strict=True):
        n_queries = pairs["query_id"].nunique()
        top_non_e = int(top_pairs["y_true"].eq(0).sum())
        record = {
            "query_group": group,
            "query_count": n_queries,
            "query_share": ratio(n_queries, total_queries),
            "pair_count": len(pairs),
            "candidate_non_e_rate": ratio(int(pairs["y_true"].eq(0).sum()), len(pairs)),
            "top5_pair_count": len(top_pairs),
            "top5_non_e_count": top_non_e,
            "top5_non_e_rate": ratio(top_non_e, len(top_pairs)),
            "top5_non_e_contribution": ratio(top_non_e, total_top_non_e),
        }
        for label in ("E", "S", "C", "I"):
            record[f"candidate_{label.lower()}_count"] = int(pairs["esci_label"].eq(label).sum())
            record[f"top5_{label.lower()}_count"] = int(top_pairs["esci_label"].eq(label).sum())
        records.append(record)
    return pd.DataFrame.from_records(records)


def read_feature_groups(project):
    path = project / "results" / "models" / "feature_columns.json"
    with path.open(encoding="utf-8") as handle:
        feature_spec = json.load(handle)
    groups = [feature_spec["groups"][name] for name in FEATURE_GROUPS]
    all_columns = [column for group in groups for column in group]
    if any(not group for group in groups) or len(all_columns) != len(set(all_columns)):
        raise ValueError(f"Expected nonempty, disjoint ablation groups in {path}")
    if set(all_columns) != set(feature_spec["full"]):
        raise ValueError(f"Ablation groups must cover exactly the full feature list in {path}")
    if set(all_columns) & set(PAIR_COLUMNS + ["query_group"]):
        raise ValueError(f"Identifiers, labels and analysis groups cannot be model features in {path}")
    return groups


def validation_records(validation, scores, variant, feature_count):
    scored = validation.assign(exact_match_score=scores)
    top = top_results(scored, "exact_match_score")
    for (group, pairs), (_, top_pairs) in zip(query_segments(scored), query_segments(top), strict=True):
        positives = int(pairs["y_true"].sum())
        top_positives = int(top_pairs["y_true"].sum())
        ap = np.nan
        if 0 < positives < len(pairs):
            ap = average_precision_score(pairs["y_true"], pairs["exact_match_score"])
        yield {
            "variant": variant,
            "feature_count": feature_count,
            "query_group": group,
            "query_count": pairs["query_id"].nunique(),
            "pair_count": len(pairs),
            "e_count": positives,
            "e_rate": ratio(positives, len(pairs)),
            "average_precision_e": ap,
            "precision_at_5_e": ratio(top_positives, len(top_pairs)),
            "recall_at_5_e": ratio(top_positives, positives),
        }


def ablation_table(train, validation, groups):
    if set(train["query_id"]) & set(validation["query_id"]):
        raise ValueError("Training and validation contain overlapping query_id values")
    if set(train["example_id"]) & set(validation["example_id"]):
        raise ValueError("Training and validation contain overlapping example_id values")
    if train["y_true"].nunique() != 2:
        raise ValueError("Ablation requires both target classes in the training data")

    records = []
    columns = []
    variants = ["lexical", "lexical_plus_query_constraints", "full"]
    for variant, group in zip(variants, groups, strict=True):
        columns.extend(group)
        model = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            StandardScaler(),
            LogisticRegression(C=1.0, solver="lbfgs", max_iter=500),
        )
        with threadpool_limits(limits=4, user_api="blas"):
            model.fit(train[columns], train["y_true"])
            scores = model.predict_proba(validation[columns])[:, 1]
        records.extend(validation_records(validation, scores, variant, len(columns)))
    return pd.DataFrame.from_records(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--stage", required=True, choices=["eda", "ablation"])
    args = parser.parse_args()
    config_file = args.config.resolve()
    project = config_file.parent
    with config_file.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    output_dir = project / "results" / "tables"
    if args.stage == "eda":
        train = load_analysis_data(project, config, "train", ["bm25_score"])
        outputs = {"feature_eda_train.csv": eda_table(train)}
    else:
        groups = read_feature_groups(project)
        columns = [column for group in groups for column in group]
        train = load_analysis_data(project, config, "train", columns)
        validation = load_analysis_data(project, config, "validation", columns)
        metrics = ablation_table(train, validation, groups)
        overall = metrics["query_group"].eq("overall")
        outputs = {
            "feature_ablation_validation.csv": metrics.loc[overall],
            "feature_ablation_validation_groups.csv": metrics.loc[~overall],
        }

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in outputs.items():
        out_path = output_dir / name
        table.to_csv(out_path, index=False, float_format="%.8f", encoding="utf-8")
        print(f"Wrote {out_path} ({len(table):,} rows)")


if __name__ == "__main__":
    main()
