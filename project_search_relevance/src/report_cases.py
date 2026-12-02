"""Export reviewed, within-query BM25 examples from the ESCI validation set."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .features import read_configuration, temporary_path


# These case IDs were reviewed against the displayed query and full product title.
# Each theme has one high-BM25 non-E candidate and an E comparison for the same query.
CASES = [
    ("重量规格", "高位非E", 802888, "S", "unit_conflict_rate",
     "查询要求 50 lb，标题注明 20 lb。"),
    ("重量规格", "同查询E对照", 802900, "E", "unit_conflict_rate",
     "标题注明 50 Lbs. Bag，与查询重量一致。"),
    ("设备版本", "高位非E", 1583369, "S", "device_version_conflict",
     "标题符合 XL 和 128GB，设备是 Pixel 4 XL，查询型号是 Pixel 3 XL。"),
    ("设备版本", "同查询E对照", 1583376, "E", "device_version_conflict",
     "标题同时出现 Pixel 3 XL 和 128GB。"),
    ("否定约束", "高位非E", 1854948, "I", "title_explicitly_includes_query_exclusion",
     "查询要求 without wheels，标题明确写着 with Wheels。"),
    ("否定约束", "同查询E对照", 1854941, "E", "title_explicitly_includes_query_exclusion",
     "标题明确写着 Without Wheels。"),
    ("主商品与配件", "高位非E", 1795970, "C", "query_main_in_title_reference_only_idf",
     "标题的商品是 Replacement Ear Pads，耳机型号出现在 for 引出的适配对象中。"),
    ("主商品与配件", "同查询E对照", 1795976, "E", "query_main_in_title_reference_only_idf",
     "标题的商品是 Sennheiser HD 8 DJ 耳机。"),
    ("全词命中与商品角色", "高位非E", 2186888, "I", "query_coverage",
     "标题覆盖全部查询词，开头标明商品为 Elderly Monitoring Pager。"),
    ("全词命中与商品角色", "同查询E对照", 2186894, "E", "query_coverage",
     "标题也覆盖全部查询词，直接标明是家用无线门铃。"),
]

PAIR_COLUMNS = [
    "example_id", "query_id", "product_id", "split", "query", "product_title",
    "esci_label", "y_true",
]
DISPLAY_SIGNALS = {
    "data/processed/features_validation.parquet": [
        "tfidf_cosine", "query_coverage", "semantic_q_title", "negated_term_hit_title",
        "negated_phrase_hit_title",
    ],
    "data/processed/factor_pool/factors_validation.parquet": [
        "unit_conflict_rate", "device_version_conflict", "title_explicitly_includes_query_exclusion",
    ],
    "data/processed/factor_pool_round2/factors_validation.parquet": [
        "title_has_role_clause", "query_main_in_title_reference_only_idf",
    ],
}


def merge_validation_column_set(pairs, path, columns):
    values = pd.read_parquet(path, columns=["example_id", *columns])
    if not values["example_id"].is_unique or set(values["example_id"]) != set(pairs["example_id"]):
        raise ValueError(f"IDs in {path} do not match A's validation set one to one.")
    return pairs.merge(values, on="example_id", how="left", validate="one_to_one")


def reviewed_cases(project, validation):
    pairs = pd.read_parquet(validation, columns=PAIR_COLUMNS)
    if set(pairs["split"]) != {"validation"} or not pairs["example_id"].is_unique:
        raise ValueError("Expected one row per example in A's validation set.")
    labels_match = pairs["y_true"].eq(pairs["esci_label"].eq("E").astype("int8"))
    if not labels_match.all():
        raise ValueError("Expected E=1 and S/C/I=0.")
    predictions = project / "results/predictions/bm25_validation.parquet"
    ranked = merge_validation_column_set(pairs, predictions, ["bm25_score"])
    if not np.isfinite(ranked["bm25_score"]).all():
        raise ValueError("BM25 scores must be finite.")
    ranked = ranked.sort_values(["query_id", "bm25_score", "example_id"], ascending=[True, False, True])
    ranked["bm25_rank_in_query"] = ranked.groupby("query_id", sort=False).cumcount() + 1
    for path, columns in DISPLAY_SIGNALS.items():
        ranked = merge_validation_column_set(ranked, project / path, columns)

    selections = pd.DataFrame(
        CASES,
        columns=["theme", "case_role", "example_id", "expected_label", "salient_factor", "title_observation"],
    )
    cases = selections.merge(ranked, on="example_id", how="left", validate="one_to_one", indicator=True)
    if not cases["_merge"].eq("both").all() or not cases["expected_label"].eq(cases["esci_label"]).all():
        raise ValueError("A reviewed case is absent or its ESCI label has changed.")
    if not cases.groupby("theme")["query_id"].nunique().eq(1).all():
        raise ValueError("Every case and its E comparison must come from the same query.")
    non_e = cases["esci_label"].ne("E")
    if not cases.loc[non_e, "bm25_rank_in_query"].le(5).all():
        raise ValueError("A reviewed non-E case no longer ranks in the BM25 top five.")

    cases["salient_factor_value"] = [
        cases.at[index, factor] for index, factor in cases["salient_factor"].items()
    ]
    return cases[[
        "theme", "case_role", "split", "query_id", "example_id", "product_id",
        "query", "product_title", "esci_label", "y_true", "bm25_score", "bm25_rank_in_query",
        "salient_factor", "salient_factor_value", "title_observation",
        *[column for columns in DISPLAY_SIGNALS.values() for column in columns],
    ]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    project, config = read_configuration(args.config)
    cases = reviewed_cases(project, project / config["data"]["pairs_validation"])
    output = project / "results/tables/handoff_b_error_cases.csv"
    pending = temporary_path(output)
    try:
        cases.to_csv(pending, index=False, encoding="utf-8-sig", float_format="%.8f")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"Wrote {output.relative_to(project)} ({len(cases)} reviewed validation examples).")


if __name__ == "__main__":
    main()
