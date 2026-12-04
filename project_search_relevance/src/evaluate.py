"""Unified evaluation of the four methods (M0/M1/M2/M3).

Reads the frozen prediction files (validation and test) and produces:
- `model_comparison.csv` and `model_comparison_validation.csv`
- `pr_points.csv` (precision-recall curve data, recall grid)
- `confusion_matrices.csv`
- `error_cases.csv` (representative error cases with text)

Positive class is exact match E (`y_true=1`). `match_score` is the E-direction
score (higher = more E); `y_pred=1` means predicted E at the frozen threshold.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml
from sklearn.metrics import average_precision_score, precision_recall_curve

MODELS = ["bm25", "lr_tfidf", "lr_full", "lightgbm_full"]
ERROR_SAMPLE_SIZE = 5
PR_RECALL_GRID = np.linspace(0.0, 1.0, 201)


def read_configuration(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        return path.parent, yaml.safe_load(handle)


def load_predictions(results_root, split):
    tables = {}
    for name in MODELS:
        path = results_root / "predictions" / f"{name}_{split}.parquet"
        tables[name] = pq.read_table(path)
    return tables


def compute_metrics(y_true, match_score, y_pred):
    ap = float(average_precision_score(y_true, match_score))
    tp = int(np.count_nonzero((y_pred == 1) & (y_true == 1)))
    fp = int(np.count_nonzero((y_pred == 1) & (y_true == 0)))
    fn = int(np.count_nonzero((y_pred == 0) & (y_true == 1)))
    tn = int(np.count_nonzero((y_pred == 0) & (y_true == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "n_pairs": int(len(y_true)), "n_positive": int(np.count_nonzero(y_true == 1)),
        "positive_rate": round(float(np.mean(y_true == 1)), 6),
        "ap": round(ap, 6), "precision": round(precision, 6),
        "recall": round(recall, 6), "f1": round(f1, 6),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "false_positive_rate": round(fpr, 6),
    }


def pr_envelope(y_true, match_score):
    precision, recall, _ = precision_recall_curve(y_true, match_score)
    envelope = np.array([
        precision[recall >= r].max() if (recall >= r).any() else 0.0
        for r in PR_RECALL_GRID
    ])
    return envelope


def write_records(path, fieldnames, records):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def evaluate_split(results_root, split, thresholds, output_comparison):
    tables = load_predictions(results_root, split)
    comparison = []
    confusion = []
    pr_records = []
    for name in MODELS:
        table = tables[name]
        y_true = table["y_true"].to_numpy()
        match = table["match_score"].to_numpy()
        y_pred = table["y_pred"].to_numpy()
        metrics = compute_metrics(y_true, match, y_pred)
        comparison.append({
            "split": split, "model_name": name,
            "threshold": round(float(thresholds[name]["threshold"]), 6),
            **metrics,
        })
        confusion.append({
            "split": split, "model_name": name,
            "tp": metrics["tp"], "fp": metrics["fp"],
            "fn": metrics["fn"], "tn": metrics["tn"],
        })
        envelope = pr_envelope(y_true, match)
        for recall, precision in zip(PR_RECALL_GRID, envelope, strict=True):
            pr_records.append({
                "split": split, "model_name": name,
                "recall": round(float(recall), 6), "precision": round(float(precision), 6),
            })
    write_records(
        results_root / f"tables/{output_comparison}",
        list(comparison[0].keys()), comparison,
    )
    return comparison, confusion, pr_records


def build_error_cases(project, results_root, tables, pairs_test_path):
    """Collect representative error cases from the test split with query/title text."""
    bm25 = tables["bm25"]
    example_id = bm25["example_id"].to_numpy()
    query_id = bm25["query_id"].to_numpy()
    y_true = bm25["y_true"].to_numpy()
    esci_label = bm25["esci_label"].to_numpy()
    scores = {name: tables[name]["match_score"].to_numpy() for name in MODELS}
    preds = {name: tables[name]["y_pred"].to_numpy() for name in MODELS}

    # BM25 rank within each query (higher match_score -> rank 1).
    df = pd.DataFrame({
        "query_id": query_id, "score": scores["bm25"],
        "idx": np.arange(len(example_id)),
    })
    df["rank"] = df.groupby("query_id")["score"].rank(
        method="average", ascending=False,
    ).astype("int64")
    bm25_rank = df["rank"].to_numpy()

    flags = {}
    flags["bm25_top10_nonE"] = (bm25_rank <= 10) & (y_true == 0)
    flags["m1_wrong_m2_right"] = (preds["lr_tfidf"] != y_true) & (preds["lr_full"] == y_true)
    flags["m2_wrong_m3_right"] = (preds["lr_full"] != y_true) & (preds["lightgbm_full"] == y_true)
    flags["m3_wrong_m2_right"] = (preds["lightgbm_full"] != y_true) & (preds["lr_full"] == y_true)
    flags["m3_false_positive"] = (preds["lightgbm_full"] == 1) & (y_true == 0)
    flags["m3_false_negative"] = (preds["lightgbm_full"] == 0) & (y_true == 1)

    text = pq.read_table(
        pairs_test_path,
        columns=["example_id", "query", "product_title"],
    ).to_pandas()

    rows = []
    for category, mask in flags.items():
        indices = np.where(mask)[0]
        selected = indices[:ERROR_SAMPLE_SIZE]
        for i in selected:
            meta = text.loc[text["example_id"] == example_id[i]]
            query = meta["query"].iloc[0] if len(meta) else ""
            title = meta["product_title"].iloc[0] if len(meta) else ""
            rows.append({
                "error_category": category,
                "example_id": int(example_id[i]),
                "query_id": int(query_id[i]),
                "esci_label": str(esci_label[i]),
                "y_true": int(y_true[i]),
                "query": str(query),
                "product_title": str(title),
                "bm25_match_score": round(float(scores["bm25"][i]), 6),
                "lr_tfidf_match_score": round(float(scores["lr_tfidf"][i]), 6),
                "lr_full_match_score": round(float(scores["lr_full"][i]), 6),
                "lightgbm_match_score": round(float(scores["lightgbm_full"][i]), 6),
                "bm25_y_pred": int(preds["bm25"][i]),
                "lr_tfidf_y_pred": int(preds["lr_tfidf"][i]),
                "lr_full_y_pred": int(preds["lr_full"][i]),
                "lightgbm_y_pred": int(preds["lightgbm_full"][i]),
            })
    if rows:
        write_records(
            results_root / "tables/error_cases.csv",
            list(rows[0].keys()), rows,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--results-root", default=None,
                        help="Optional override for the results/ directory (defaults to project/results).")
    parser.add_argument("--pairs-test", default=None,
                        help="Path to the test pairs parquet for error-case text (defaults to ESCI pairs_test).")
    args = parser.parse_args()

    project, _ = read_configuration(args.config)
    results_root = (Path(args.results_root).resolve() if args.results_root
                    else project / "results")
    pairs_test = Path(args.pairs_test) if args.pairs_test else project / "data/processed/pairs_test.parquet"
    thresholds = json.loads(
        (results_root / "models/thresholds.json").read_text(encoding="utf-8"),
    )

    validation_comparison, validation_confusion, validation_pr = evaluate_split(
        results_root, "validation", thresholds, "model_comparison_validation.csv",
    )
    test_comparison, test_confusion, test_pr = evaluate_split(
        results_root, "test", thresholds, "model_comparison.csv",
    )

    write_records(
        results_root / "tables/confusion_matrices.csv",
        list(validation_confusion[0].keys()),
        validation_confusion + test_confusion,
    )
    write_records(
        results_root / "tables/pr_points.csv",
        list(validation_pr[0].keys()),
        validation_pr + test_pr,
    )

    test_tables = load_predictions(results_root, "test")
    build_error_cases(project, results_root, test_tables, pairs_test)

    print("Validation comparison:", flush=True)
    for row in validation_comparison:
        print(f"  {row['model_name']:16s} AP={row['ap']:.4f} F1={row['f1']:.4f} "
              f"P={row['precision']:.4f} R={row['recall']:.4f}", flush=True)
    print("Test comparison:", flush=True)
    for row in test_comparison:
        print(f"  {row['model_name']:16s} AP={row['ap']:.4f} F1={row['f1']:.4f} "
              f"P={row['precision']:.4f} R={row['recall']:.4f}", flush=True)
    print("evaluate.py finished.", flush=True)


if __name__ == "__main__":
    main()
