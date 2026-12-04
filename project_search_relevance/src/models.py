"""Train the three supervised models (M1/M2/M3) and freeze predictions.

C's responsibilities:
- M1 `lr_tfidf`: TF-IDF cosine + Logistic Regression (single feature).
- M2 `lr_full`: 56 features + Logistic Regression.
- M3 `lightgbm_full`: same 56 features + LightGBM.
- Select hyperparameters and per-model classification thresholds on the
  validation split only; freeze them before scoring the test split.
- Save model bundles, thresholds, best parameters, tuning log, feature
  importance, and unified prediction files for validation and test.

Positive class is exact match E (`y_true=1`), following the B handoff.
Higher `match_score` means more likely E; `risk_score = 1 - match_score`.
"""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import joblib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb

# Fixed model identity used by the whole team.
MODEL_BM25 = "bm25"
MODEL_LR_TFIDF = "lr_tfidf"
MODEL_LR_FULL = "lr_full"
MODEL_LIGHTGBM = "lightgbm_full"
SUPERVISED_MODELS = (MODEL_LR_TFIDF, MODEL_LR_FULL, MODEL_LIGHTGBM)

SEED = 42
POSITIVE = "E"

# Small, fixed tuning grids agreed by the team (see the ABCD handbook §5.4).
LR_C_GRID = (0.1, 1.0, 10.0)
LGBM_GRID = (
    {"num_leaves": 15, "min_child_samples": 20},
    {"num_leaves": 15, "min_child_samples": 50},
    {"num_leaves": 31, "min_child_samples": 20},
    {"num_leaves": 31, "min_child_samples": 50},
)
LGBM_LEARNING_RATE = 0.05
LGBM_N_ESTIMATORS = 1000
LGBM_EARLY_STOPPING = 50
# Early stopping watches a fast ranking proxy (AUC); final selection still uses AP.
LGBM_EARLY_STOP_METRIC = "auc"
LR_MAX_ITER = 2000

PREDICTION_COLUMNS = [
    "model_name", "example_id", "query_id", "product_id", "split",
    "esci_label", "y_true", "match_score", "risk_score", "y_pred",
]


def read_configuration(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as handle:
        return path.parent, yaml.safe_load(handle)


def atomic_replace(destination, writer):
    """Write `destination` through a sibling temp file and replace atomically."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, pending = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent,
    )
    os.close(handle)
    try:
        writer(Path(pending))
        os.replace(pending, destination)
    finally:
        if os.path.exists(pending):
            os.unlink(pending)


def write_json(value, destination):
    def emit(path):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    atomic_replace(destination, emit)


def load_spec(spec_path):
    return json.loads(Path(spec_path).read_text(encoding="utf-8"))


def load_split(project, spec, split, columns):
    files = spec["files"][split]
    features = pq.read_table(project / files["features"])
    labels = pq.read_table(project / files["labels"])
    feature_ids = features["example_id"].to_numpy()
    label_ids = labels["example_id"].to_numpy()
    if len(features) != len(labels) or not np.array_equal(feature_ids, label_ids):
        raise ValueError(f"Feature/label rows or example_id differ for {split}.")
    if len(np.unique(label_ids)) != len(label_ids):
        raise ValueError(f"Duplicate example_id in {split}.")
    x = np.column_stack([features[name].to_numpy() for name in columns]).astype(np.float64)
    y = labels["y_true"].to_numpy().astype(np.int8)
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) != 2:
        raise ValueError(f"{split} must contain both classes.")
    return x, y, labels


def build_lr(c, max_iter=LR_MAX_ITER):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            C=c, solver="lbfgs", max_iter=max_iter, random_state=SEED,
        )),
    ])


def build_lgbm(params):
    return lgb.LGBMClassifier(
        objective="binary",
        boosting_type="gbdt",
        learning_rate=LGBM_LEARNING_RATE,
        num_leaves=params["num_leaves"],
        min_child_samples=params["min_child_samples"],
        n_estimators=LGBM_N_ESTIMATORS,
        random_state=SEED,
        n_jobs=-1,
        verbose=-1,
    )


def tune_lr(x_train, y_train, x_validation, y_validation, columns):
    rows = []
    best = None
    for c in LR_C_GRID:
        started = time.perf_counter()
        model = build_lr(c)
        model.fit(x_train, y_train)
        score = model.predict_proba(x_validation)[:, 1]
        ap = float(average_precision_score(y_validation, score))
        elapsed = time.perf_counter() - started
        converged = bool(model.named_steps["lr"].n_iter_[0] < LR_MAX_ITER)
        rows.append({
            "model": "lr", "features": len(columns), "C": c, "validation_ap": ap,
            "seconds": round(elapsed, 3), "converged": converged,
        })
        if best is None or ap > best["validation_ap"]:
            best = {"C": c, "model": model, "validation_ap": ap}
    return best, rows


def tune_lgbm(x_train, y_train, x_validation, y_validation, columns):
    rows = []
    best = None
    for params in LGBM_GRID:
        started = time.perf_counter()
        print(f"  LightGBM {params}: training...", flush=True)
        model = build_lgbm(params)
        model.fit(
            x_train, y_train,
            eval_set=[(x_validation, y_validation)],
            eval_metric=LGBM_EARLY_STOP_METRIC,
            callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, first_metric_only=True)],
        )
        score = model.predict_proba(x_validation)[:, 1]
        ap = float(average_precision_score(y_validation, score))
        elapsed = time.perf_counter() - started
        iterations = int(getattr(model, "best_iteration_", 0) or 0)
        print(f"  LightGBM {params}: AP={ap:.4f}, best_iter={iterations}, "
              f"{elapsed:.1f}s", flush=True)
        rows.append({
            "model": "lightgbm", "features": len(columns),
            "num_leaves": params["num_leaves"],
            "min_child_samples": params["min_child_samples"],
            "validation_ap": ap, "seconds": round(elapsed, 3),
            "best_iteration": iterations,
        })
        if best is None or ap > best["validation_ap"]:
            best = {**params, "model": model, "validation_ap": ap,
                    "best_iteration": iterations}
    return best, rows


def choose_threshold(scores, labels):
    """Choose the threshold maximizing E-class F1; ties prefer a higher threshold."""
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = 2 * precision * recall / (precision + recall)
    f1 = np.nan_to_num(f1, nan=0.0)
    best_index = int(np.argmax(f1))
    best_f1 = float(f1[best_index])
    # thresholds has length len(precision) - 1; tie-break by highest threshold.
    selected = float(thresholds[best_index]) if best_index < len(thresholds) else 0.5
    tied = np.where(np.isclose(f1, best_f1))[0]
    if len(tied) > 1:
        candidates = [thresholds[i] for i in tied if i < len(thresholds)]
        if candidates:
            selected = max(candidates)
    return selected, best_f1


def score_arrays(model_kind, model, x):
    if model_kind == "lr":
        return model.predict_proba(x)[:, 1]
    return model.predict_proba(x)[:, 1]


def prediction_table(labels, model_name, match_score, threshold):
    match = np.asarray(match_score, dtype=np.float64)
    if not np.isfinite(match).all() or np.any((match < 0) | (match > 1)):
        raise ValueError(f"Non-finite or out-of-range match scores for {model_name}.")
    risk = 1.0 - match
    y_pred = (match >= threshold).astype(np.int8)
    return pa.table({
        "model_name": pa.array([model_name] * len(labels), type=pa.string()),
        "example_id": labels["example_id"].cast(pa.int64()),
        "query_id": labels["query_id"].cast(pa.int64()),
        "product_id": labels["product_id"].cast(pa.string()),
        "split": labels["split"].cast(pa.string()),
        "esci_label": labels["esci_label"].cast(pa.string()),
        "y_true": labels["y_true"].cast(pa.int8()),
        "match_score": pa.array(match, type=pa.float64()),
        "risk_score": pa.array(risk, type=pa.float64()),
        "y_pred": pa.array(y_pred, type=pa.int8()),
    })


def finalize_bm25(results_root, split, threshold):
    """Add y_pred to the frozen BM25 prediction file using the fixed threshold."""
    path = results_root / "predictions" / f"bm25_{split}.parquet"
    table = pq.read_table(path)
    if set(table["model_name"].to_pylist()) != {MODEL_BM25}:
        raise ValueError(f"Unexpected BM25 model identity in {path.name}.")
    match = table["match_score"].to_numpy()
    y_pred = (match >= threshold).astype(np.int8)
    columns = [c for c in table.schema.names if c != "y_pred"] + ["y_pred"]
    values = [table[c] for c in columns if c != "y_pred"]
    values.append(pa.array(y_pred, type=pa.int8()))
    updated = pa.table(values, names=columns)

    def emit(pending):
        pq.write_table(updated, pending, compression="zstd")
    atomic_replace(path, emit)
    print(f"predictions/bm25_{split}.parquet: y_pred applied (threshold={threshold:.6f}).", flush=True)


def write_predictions(results_root, split, model_name, labels, match_score, threshold):
    table = prediction_table(labels, model_name, match_score, threshold)
    path = results_root / "predictions" / f"{model_name}_{split}.parquet"

    def emit(pending):
        pq.write_table(table, pending, compression="zstd")
    atomic_replace(path, emit)
    print(f"predictions/{model_name}_{split}.parquet: {len(table):,} rows.", flush=True)


def feature_importance_table(model, columns):
    booster = model.booster_
    gain = booster.feature_importance(importance_type="gain")
    split = booster.feature_importance(importance_type="split")
    gain_sum = gain.sum()
    normalized = gain / gain_sum if gain_sum else np.zeros_like(gain)
    records = []
    for name, g, s, n in zip(columns, gain, split, normalized, strict=True):
        records.append({
            "feature": name, "gain": float(g), "split": int(s),
            "gain_normalized": float(n), "importance_type": "gain",
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--results-root", default=None,
                        help="Optional override for the results/ directory (defaults to project/results).")
    parser.add_argument("--spec", default=None,
                        help="Path to the feature_columns JSON (defaults to ESCI feature_columns_56.json).")
    args = parser.parse_args()

    project, config = read_configuration(args.config)
    results_root = (Path(args.results_root).resolve() if args.results_root
                    else project / "results")
    spec_path = Path(args.spec) if args.spec else results_root / "models/feature_columns_56.json"
    spec = load_spec(spec_path)
    simple_columns = spec["simple"]
    full_columns = spec["full"]
    models_dir = results_root / "models"

    print("Loading train/validation features...", flush=True)
    x_train, y_train, train_labels = load_split(project, spec, "train", full_columns)
    x_validation, y_validation, validation_labels = load_split(
        project, spec, "validation", full_columns,
    )
    tfidf_train = x_train[:, [full_columns.index(simple_columns[0])]]
    tfidf_validation = x_validation[:, [full_columns.index(simple_columns[0])]]

    tuning_rows = []
    best_parameters = {"seed": SEED, "positive": POSITIVE, "metrics": {"sorting": "AP"}}
    bundles = {}

    # --- M1: TF-IDF cosine + Logistic Regression ---------------------------------
    print("Tuning M1 (LR on tfidf_cosine)...", flush=True)
    best_lr1, rows = tune_lr(tfidf_train, y_train, tfidf_validation, y_validation, simple_columns)
    tuning_rows += rows
    bundles[MODEL_LR_TFIDF] = {
        "model_name": MODEL_LR_TFIDF, "kind": "lr", "model": best_lr1["model"],
        "feature_columns": list(simple_columns), "C": best_lr1["C"],
    }
    best_parameters[MODEL_LR_TFIDF] = {"C": best_lr1["C"],
                                        "validation_ap": best_lr1["validation_ap"]}

    # --- M2: full features + Logistic Regression ----------------------------------
    print("Tuning M2 (LR on full features)...", flush=True)
    best_lr2, rows = tune_lr(x_train, y_train, x_validation, y_validation, full_columns)
    tuning_rows += rows
    bundles[MODEL_LR_FULL] = {
        "model_name": MODEL_LR_FULL, "kind": "lr", "model": best_lr2["model"],
        "feature_columns": list(full_columns), "C": best_lr2["C"],
    }
    best_parameters[MODEL_LR_FULL] = {"C": best_lr2["C"],
                                      "validation_ap": best_lr2["validation_ap"]}

    # --- M3: full features + LightGBM ----------------------------------------------
    print("Tuning M3 (LightGBM on full features)...", flush=True)
    best_lgb, rows = tune_lgbm(x_train, y_train, x_validation, y_validation, full_columns)
    tuning_rows += rows
    bundles[MODEL_LIGHTGBM] = {
        "model_name": MODEL_LIGHTGBM, "kind": "lightgbm", "model": best_lgb["model"],
        "feature_columns": list(full_columns),
        "num_leaves": best_lgb["num_leaves"],
        "min_child_samples": best_lgb["min_child_samples"],
        "best_iteration": best_lgb["best_iteration"],
    }
    best_parameters[MODEL_LIGHTGBM] = {
        "num_leaves": best_lgb["num_leaves"],
        "min_child_samples": best_lgb["min_child_samples"],
        "learning_rate": LGBM_LEARNING_RATE,
        "best_iteration": best_lgb["best_iteration"],
        "validation_ap": best_lgb["validation_ap"],
    }

    # --- Save models and parameters -------------------------------------------------
    for name, bundle in bundles.items():
        payload = {k: v for k, v in bundle.items() if k != "model"}
        payload["model"] = bundle["model"]

        def emit(pending, payload=payload):
            joblib.dump(payload, pending, compress=3)
        atomic_replace(models_dir / f"{name}.joblib", emit)
        print(f"results/models/{name}.joblib saved.", flush=True)

    write_json(best_parameters, models_dir / "best_parameters.json")

    def emit_tuning(pending):
        import csv
        fieldnames = ["model", "features", "C", "num_leaves", "min_child_samples",
                      "validation_ap", "seconds", "converged", "best_iteration"]
        with open(pending, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames, restval="")
            writer.writeheader()
            writer.writerows(tuning_rows)
    atomic_replace(results_root / "tables/tuning_results.csv", emit_tuning)

    # --- Validation scores and thresholds for all four models -----------------------
    validation_scores = {}
    validation_scores[MODEL_BM25] = pq.read_table(
        results_root / "predictions/bm25_validation.parquet",
    )["match_score"].to_numpy()
    for name, bundle in bundles.items():
        kind = "lr" if bundle["kind"] == "lr" else "lightgbm"
        x = tfidf_validation if name == MODEL_LR_TFIDF else x_validation
        validation_scores[name] = score_arrays(kind, bundle["model"], x)

    thresholds = {}
    for name, scores in validation_scores.items():
        threshold, f1 = choose_threshold(scores, y_validation)
        thresholds[name] = {
            "threshold": threshold, "validation_f1": f1,
            "rule": "maximize E-class F1 on validation; ties prefer higher threshold",
        }
    write_json(thresholds, models_dir / "thresholds.json")
    best_parameters["thresholds"] = thresholds
    write_json(best_parameters, models_dir / "best_parameters.json")

    # --- Write validation predictions for supervised models -------------------------
    for name, bundle in bundles.items():
        kind = "lr" if bundle["kind"] == "lr" else "lightgbm"
        scores = validation_scores[name]
        write_predictions(results_root, "validation", name, validation_labels,
                          scores, thresholds[name]["threshold"])
    finalize_bm25(results_root, "validation", thresholds[MODEL_BM25]["threshold"])

    # --- Feature importance (LightGBM gain and split) --------------------------------
    importance = feature_importance_table(best_lgb["model"], full_columns)
    def emit_importance(pending):
        import csv
        with open(pending, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(importance[0].keys()))
            writer.writeheader()
            writer.writerows(importance)
    atomic_replace(results_root / "tables/feature_importance.csv", emit_importance)

    # --- Frozen test predictions -----------------------------------------------------
    print("Scoring test split with frozen models...", flush=True)
    x_test, y_test, test_labels = load_split(project, spec, "test", full_columns)
    tfidf_test = x_test[:, [full_columns.index(simple_columns[0])]]
    for name, bundle in bundles.items():
        kind = "lr" if bundle["kind"] == "lr" else "lightgbm"
        x = tfidf_test if name == MODEL_LR_TFIDF else x_test
        scores = score_arrays(kind, bundle["model"], x)
        write_predictions(results_root, "test", name, test_labels,
                          scores, thresholds[name]["threshold"])
    finalize_bm25(results_root, "test", thresholds[MODEL_BM25]["threshold"])

    print("models.py finished.", flush=True)


if __name__ == "__main__":
    main()
