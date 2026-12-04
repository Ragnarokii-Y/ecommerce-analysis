"""Generate the 28 base features and BM25 baseline for Home Depot.

Reuses B's feature functions (features.py) with Home Depot pairs. Positive class
is relevance == 3 (exact match), y_true=1; everything else is 0, following A's
build_home_depot.py. Writes outputs to an --output-root so the sandboxed process
can stage results, then the caller copies them into the project tree.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from .features import (
    FULL, GROUPS, bm25_weights, build_split, fit_statistics,
    read_configuration, temporary_path, tokenize as stable_tokenize, write_json,
)

SPLITS = ("train", "validation", "test")
LABEL_COLUMNS = ["example_id", "query_id", "product_id", "split", "esci_label", "y_true"]


def bm25_prediction_table(pairs_path, features_path):
    pairs = pd.read_parquet(pairs_path, columns=LABEL_COLUMNS)
    features = pd.read_parquet(features_path, columns=["example_id", "bm25_score"])
    if not pairs["example_id"].is_unique or not features["example_id"].is_unique:
        raise ValueError("Duplicate example_id in Home Depot pairs or features.")
    if not np.array_equal(pairs["example_id"].to_numpy(), features["example_id"].to_numpy()):
        raise ValueError("Feature IDs must match Home Depot pair IDs exactly.")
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


def write_spec(output_root, feature_dir):
    spec = {
        "label": {"column": "y_true", "positive": "relevance>=3.0"},
        "join_key": "example_id",
        "simple": ["tfidf_cosine"],
        "full": FULL,
        "groups": GROUPS,
        "files": {
            split: {
                "features": str(feature_dir / f"features_{split}.parquet"),
                "labels": f"data/processed/home_depot/pairs_{split}.parquet",
            }
            for split in SPLITS
        },
    }
    write_json(spec, output_root / "results/models/feature_columns.json")
    return spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output-root", required=True,
                        help="Writable staging directory for Home Depot features and results.")
    args = parser.parse_args()

    project, config = read_configuration(args.config)
    settings = config["features"]
    hd_dir = project / config["home_depot"]["processed_dir"]
    output_root = Path(args.output_root).resolve()
    feature_dir = output_root / "features"
    models_dir = output_root / "results/models"
    predictions_dir = output_root / "results/predictions"
    for d in (feature_dir, models_dir, predictions_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Fit TF-IDF and BM25 statistics on the Home Depot training titles.
    vectorizer, statistics = fit_statistics(hd_dir / "pairs_train.parquet", settings)
    vectorizer.tokenizer = stable_tokenize
    pending = temporary_path(models_dir / "tfidf_vectorizer.joblib")
    try:
        joblib.dump(vectorizer, pending, compress=3)
        pending.replace(models_dir / "tfidf_vectorizer.joblib")
    finally:
        pending.unlink(missing_ok=True)
    write_json(statistics, models_dir / "bm25_statistics.json")

    # Generate the 28 features for each split.
    weights = bm25_weights(statistics)
    for split in SPLITS:
        source = hd_dir / f"pairs_{split}.parquet"
        output = feature_dir / f"features_{split}.parquet"
        build_split(source, output, project, settings, vectorizer, statistics, full=True)
        print(f"features_{split}.parquet: generated.", flush=True)

    # BM25 predictions for validation and test.
    for split in ("validation", "test"):
        pairs_path = hd_dir / f"pairs_{split}.parquet"
        features_path = feature_dir / f"features_{split}.parquet"
        result = bm25_prediction_table(pairs_path, features_path)
        out = predictions_dir / f"bm25_{split}.parquet"
        pending = temporary_path(out)
        try:
            result.to_parquet(pending, index=False, compression="zstd")
            pending.replace(out)
        finally:
            pending.unlink(missing_ok=True)
        print(f"bm25_{split}.parquet: {len(result):,} rows.", flush=True)

    # Write the feature-columns spec (used by models.py via --spec).
    write_spec(output_root, feature_dir)
    print("feature_columns.json written.", flush=True)
    print(f"Home Depot feature counts: {json.dumps({s: str(len(FULL)) for s in SPLITS})}", flush=True)


if __name__ == "__main__":
    main()
