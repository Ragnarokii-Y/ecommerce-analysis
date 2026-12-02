"""Export M0 BM25 scores with E-positive matching and review priority."""

import argparse

import numpy as np
import pandas as pd

from .features import locations, read_configuration, temporary_path


def prediction_table(pairs, features):
    if not pairs["example_id"].is_unique or not features["example_id"].is_unique:
        raise ValueError("Duplicate example_id in pairs or features.")
    if not np.array_equal(pairs["example_id"].to_numpy(), features["example_id"].to_numpy()):
        raise ValueError("Feature IDs must match the corresponding A-split IDs exactly.")
    if not pairs["y_true"].eq(pairs["esci_label"].eq("E").astype("int8")).all():
        raise ValueError("BM25 evaluation labels must use E=1 and S/C/I=0.")
    values = features["bm25_score"].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("BM25 scores must be finite and nonnegative.")

    pairs = pairs.copy()
    pairs.insert(0, "model_name", "bm25")
    pairs["bm25_score"] = values
    groups = pairs.groupby("query_id", sort=False)["bm25_score"]
    rank = groups.rank(method="average", ascending=False).to_numpy()
    size = groups.transform("size").to_numpy()
    match = np.divide(size - rank, size - 1, out=np.full(len(size), 0.5), where=size > 1)
    pairs["match_score"] = match
    pairs["risk_score"] = 1.0 - match
    return pairs


def execute(config_path, mode, split):
    project, config = read_configuration(config_path)
    source, feature_file, _ = locations(project, config, mode, split)
    pairs = pd.read_parquet(source, columns=[
        "example_id", "query_id", "product_id", "split", "esci_label", "y_true",
    ])
    features = pd.read_parquet(feature_file, columns=["example_id", "bm25_score"])
    if set(pairs["split"]) != {split}:
        raise ValueError(f"Expected only {split} rows in {source}")
    result = prediction_table(pairs, features)

    output = project / "results/predictions"
    if mode == "development":
        output /= "development"
    output /= f"bm25_{split}.parquet"
    pending = temporary_path(output)
    try:
        result.to_parquet(pending, index=False, compression="zstd")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"{output.relative_to(project)}: {len(result):,} rows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["development", "formal"], default="development")
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    if args.split == "test" and args.mode != "formal":
        parser.error("The test split requires --mode formal.")
    execute(args.config, args.mode, args.split)


if __name__ == "__main__":
    main()
