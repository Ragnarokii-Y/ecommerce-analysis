"""Assemble and verify the frozen 56-column B-to-C handoff for ESCI."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .factor_alignment import ALIGNMENT_COLUMNS
from .factor_intent import INTENT_COLUMNS
from .factor_pool import FIELD_COLUMNS, NULLABLE_FIELD_COLUMNS, build_split
from .features import (
    FULL, RATIO_COLUMNS, bm25_weights, locations, read_configuration, temporary_path, write_json,
)


SPLITS = ("train", "validation", "test")
LABEL_COLUMNS = ["example_id", "query_id", "product_id", "split", "esci_label", "y_true"]
GROUPS = {
    "original_features": FULL,
    "title_alignment": ALIGNMENT_COLUMNS,
    "constraint_evidence": INTENT_COLUMNS,
    "field_evidence": FIELD_COLUMNS,
}
PAIR_GROUPS = {name: columns for name, columns in GROUPS.items() if name != "original_features"}
ALL_COLUMNS = FULL + [column for columns in PAIR_GROUPS.values() for column in columns]
NULLABLE = ["unsupported_title_ratio", "semantic_q_body", *NULLABLE_FIELD_COLUMNS]
HANDOFF_PATH = "data/processed/handoff_56"


def atomic_parquet(table, output):
    pending = temporary_path(output)
    try:
        pq.write_table(table, pending, compression="zstd")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze_columns(project):
    models = project / "results/models"
    baseline_file = models / "feature_columns.json"
    pool_file = models / "factor_pool_columns.json"
    baseline = json.loads(baseline_file.read_text(encoding="utf-8"))
    pool = json.loads(pool_file.read_text(encoding="utf-8"))
    if baseline["full"] != FULL or pool["baseline"] != FULL:
        raise ValueError("The checked-in source and original 28-column feature contract differ.")
    if any(pool["groups"][name] != values for name, values in PAIR_GROUPS.items()):
        raise ValueError("The supported expansion groups differ from the assessed column contract.")
    if len(ALL_COLUMNS) != 56 or len(set(ALL_COLUMNS)) != 56:
        raise ValueError("Expected exactly 56 distinct model inputs.")
    for key, name in (("vectorizer_sha256", "tfidf_vectorizer.joblib"),
                      ("bm25_sha256", "bm25_statistics.json")):
        if digest(models / name) != baseline[key]:
            raise ValueError(f"Training statistics have changed since the 28-column build: {name}")
    contract = {
        "label": {"column": "y_true", "positive": "E", "negative": ["S", "C", "I"]},
        "join_key": "example_id",
        "simple": ["tfidf_cosine"],
        "full": ALL_COLUMNS,
        "groups": GROUPS,
        "nullable_only_if_body_missing": NULLABLE,
        "requires_full_candidate_group": False,
        "files": {
            split: {"features": f"{HANDOFF_PATH}/features_{split}.parquet",
                    "labels": f"{HANDOFF_PATH}/labels_{split}.parquet"}
            for split in SPLITS
        },
        "source_contracts_sha256": {
            baseline_file.name: digest(baseline_file),
            pool_file.name: digest(pool_file),
        },
    }
    write_json(contract, models / "feature_columns_56.json")


def check_bm25(project, split, labels, features):
    scores = pq.read_table(project / "results/predictions" / f"bm25_{split}.parquet")
    for name in LABEL_COLUMNS:
        if not np.array_equal(scores[name].to_numpy(), labels[name].to_numpy()):
            raise ValueError(f"BM25 metadata differs from A input for {split}: {name}")
    if set(scores["model_name"].to_pylist()) != {"bm25"}:
        raise ValueError(f"Unexpected model identity in BM25 {split}.")
    raw = scores["bm25_score"].to_numpy()
    match = scores["match_score"].to_numpy()
    risk = scores["risk_score"].to_numpy()
    if (not np.array_equal(raw, features["bm25_score"].to_numpy())
            or not np.isfinite(match).all() or np.any((match < 0) | (match > 1))
            or not np.array_equal(risk, 1.0 - match)):
        raise ValueError(f"Unexpected BM25 score values for {split}.")


def assemble_split(project, config, split):
    pairs_file, baseline_file, _ = locations(project, config, "formal", split)
    postfix = f"{split}_pair" if split == "test" else split
    additions_file = project / "data/processed/factor_pool" / f"factors_{postfix}.parquet"
    additions_columns = [name for cols in PAIR_GROUPS.values() for name in cols]
    pairs = pq.read_table(pairs_file, columns=[*LABEL_COLUMNS, "body_missing"])
    baseline = pq.read_table(baseline_file, columns=["example_id", *FULL])
    additions = pq.read_table(additions_file, columns=["example_id", *additions_columns])
    labels = pairs.select(LABEL_COLUMNS)
    features = pa.Table.from_arrays(
        [*baseline.columns, *(additions[name] for name in additions_columns)],
        names=["example_id", *ALL_COLUMNS],
    )
    ids = labels["example_id"].to_numpy()
    if (labels["example_id"].null_count
            or len(np.unique(ids)) != len(ids)
            or not np.array_equal(ids, baseline["example_id"].to_numpy())
            or not np.array_equal(ids, additions["example_id"].to_numpy())):
        raise ValueError(f"Pair IDs differ from A or are not unique in {split}.")
    raw_labels = np.asarray(labels["esci_label"].to_pylist())
    if (set(labels["split"].to_pylist()) != {split}
            or not set(raw_labels).issubset({"E", "S", "C", "I"})
            or not np.array_equal(labels["y_true"].to_numpy(), raw_labels == "E")):
        raise ValueError(f"A label or split mapping differs in {split}.")
    missing = pairs["body_missing"].to_numpy()
    for name in ALL_COLUMNS:
        column = features[name]
        null_mask = column.is_null().to_numpy()
        if not pa.types.is_float32(column.type):
            raise ValueError(f"Expected a float32 feature: {name}.")
        if not np.array_equal(null_mask, missing if name in NULLABLE else np.zeros(len(ids), bool)):
            raise ValueError(f"Unexpected missingness in {split}: {name}")
        values = column.drop_null().to_numpy()
        if not np.isfinite(values).all():
            raise ValueError(f"Nonfinite scores in {split}: {name}")
        if name in RATIO_COLUMNS and np.any((values < 0) | (values > 1)):
            raise ValueError(f"Invalid ratio in {split}: {name}")
        if name.startswith("semantic_q_") and np.any((values < -1) | (values > 1)):
            raise ValueError(f"Invalid semantic similarity in {split}: {name}")
    if split != "train":
        check_bm25(project, split, labels, features)
    directory = project / HANDOFF_PATH
    atomic_parquet(features, directory / f"features_{split}.parquet")
    atomic_parquet(labels, directory / f"labels_{split}.parquet")
    print(f"{split}: {len(ids):,} pairs with {len(ALL_COLUMNS)} features verified.", flush=True)
    return {
        "split": split, "pairs": len(ids), "queries": len(set(labels["query_id"].to_pylist())),
        "e_labels": int(np.count_nonzero(raw_labels == "E")),
        "features": len(ALL_COLUMNS), "body_missing_pairs": int(np.count_nonzero(missing)),
        "nullable_features": len(NULLABLE), "ids_exactly_match_a": True,
        "labels_exact_match_e": True, "missing_ranges_and_finite_checked": True,
        "bm25_prediction_checked": split != "train",
    }


def execute(config_path):
    project, config = read_configuration(config_path)
    freeze_columns(project)
    test_pairs, test_baseline, models = locations(project, config, "formal", "test")
    statistics = json.loads((models / "bm25_statistics.json").read_text(encoding="utf-8"))
    build_split(
        test_pairs, test_baseline, project / "data/processed/factor_pool/factors_test_pair.parquet",
        PAIR_GROUPS, bm25_weights(statistics), config["features"]["batch_rows"],
    )
    records = [assemble_split(project, config, split) for split in SPLITS]
    summary_file = project / "results/tables/handoff_56_quality.csv"
    pending = temporary_path(summary_file)
    try:
        pd.DataFrame.from_records(records).to_csv(pending, index=False, encoding="utf-8")
        pending.replace(summary_file)
    finally:
        pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    execute(args.config)


if __name__ == "__main__":
    main()
