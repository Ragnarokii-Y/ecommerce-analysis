"""Reproduce budget curves, weighted utility and validation-selected policies.

Run from project_search_relevance with python -m src.business_analysis.
The only inputs for audit statistics are the released per-pair predictions.
"""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = ("bm25", "lr_tfidf", "lr_full", "lightgbm_full")
BUDGETS = (0, 1, 5, 10, 20, 30)
COSTS = (1, 2, 3, 4, 5, 10, 20)
ROOT = Path(__file__).resolve().parents[1] / "results"


def load_scores(root, dataset, split):
    """Validate identity, score direction and labels before aligning by example_id."""
    source = root / "predictions"
    if dataset == "home_depot":
        source /= dataset
    reference = None
    for j, name in enumerate(MODELS):
        df = pd.read_parquet(source / f"{name}_{split}.parquet")
        if (
            df.empty
            or df.example_id.duplicated().any()
            or df[["example_id", "query_id", "y_true", "split", "model_name"]].isna().any().any()
            or not df.split.eq(split).all()
            or not df.model_name.eq(name).all()
            or not df.y_true.isin([0, 1]).all()
        ):
            raise ValueError(f"Invalid IDs, split or labels: {dataset}/{name}/{split}")
        df = df.set_index("example_id").sort_index()
        if dataset == "esci" and (
            not df.esci_label.isin(list("ESCI")).all()
            or not (df.y_true == df.esci_label.eq("E")).all()
        ):
            raise ValueError("Expected E-positive ESCI labels")
        scores = df.match_score.to_numpy()
        if not np.isfinite(scores).all() or not np.allclose(df.risk_score, 1 - scores):
            raise ValueError(f"Invalid match scores: {name}")
        labels = df[["query_id", "product_id", "y_true", "esci_label"]]
        if reference is None:
            reference = labels.copy()
            out = labels.copy()
        elif not labels.equals(reference):
            raise ValueError(f"Prediction alignment failure for {name}")
        out[f"M{j}"] = scores
    return out


def budget_curve(frame, dataset, split):
    n = len(frame)
    mask = {"broad": frame.y_true.eq(0)}
    if dataset == "esci":
        mask.update({k: frame.esci_label.eq(k) for k in "SCI"})
    # Input IDs are ordered, so a stable sort breaks equal scores by example_id.
    counts = {name: int(x.sum()) for name, x in mask.items()}
    for j in range(len(MODELS)):
        model = f"M{j}"
        order = np.argsort(frame[model].to_numpy(), kind="stable")
        prefix = {
            k: np.r_[0, np.cumsum(x.to_numpy()[order], dtype=np.int64)] for k, x in mask.items()
        }
        for pct in range(51):
            k = (n * pct + 99) // 100
            for goal in ("broad", "I") if dataset == "esci" else ("broad",):
                total = counts[goal]
                hit = int(prefix[goal][k])
                yield dict(
                    dataset=dataset,
                    split=split,
                    goal=goal,
                    model=model,
                    pct=pct,
                    n=n,
                    targets=total,
                    k=k,
                    hits=hit,
                    missed=total - hit,
                    precision=hit / k if k else np.nan,
                    recall=hit / total,
                    false_review_rate=(k - hit) / (n - total),
                    random_hits=k * total / n,
                    positive_selected=k - int(prefix["broad"][k]),
                    **{x: int(prefix[x][k]) for x in "SCI" if x in prefix},
                )


def select_policies(curve):
    # Resolve ties by smaller workload and then model ID. Zero is one shared option.
    grid = curve[curve.pct.isin(BUDGETS) & ((curve.pct > 0) | (curve.model == "M0"))]
    for (dataset, goal), rows in grid.groupby(["dataset", "goal"]):
        valid = rows[rows.split == "validation"].copy()
        test = rows[rows.split == "test"].set_index(["model", "pct"])
        for cost in COSTS:
            valid["loss"] = valid.k + cost * valid.missed
            choice = valid.sort_values(["loss", "k", "model"]).iloc[0]
            r = test.loc[(choice.model, choice.pct)]
            yield {
                "dataset": dataset,
                "goal": goal,
                "c": cost,
                "model": choice.model if choice.pct else "none",
                "pct": choice.pct,
                "val_cost": choice.loss,
                "test_k": r.k,
                "test_hits": r.hits,
                "test_cost": r.k + cost * r.missed,
                "zero_cost": cost * r.targets,
                "per_1000": 1000 * (r.k + cost * r.missed) / r.n,
                "savings_per_1000": 1000 * (cost * r.hits - r.k) / r.n,
            }


def build(root):
    folder = root / "tables"
    folder.mkdir(parents=True, exist_ok=True)
    rows, cases, overlaps = [], [], []
    for dataset in ("esci", "home_depot"):
        validation_queries = set()
        for split in ("validation", "test"):
            df = load_scores(root, dataset, split)
            if split == "validation":
                validation_queries = set(df.query_id)
            elif not validation_queries.isdisjoint(df.query_id):
                raise ValueError(f"Overlapping validation and test queries: {dataset}")
            rows.extend(budget_curve(df, dataset, split))
            if dataset == "esci":
                k = (len(df) + 4) // 5
                a, b = [df[m].rank(method="first") <= k for m in ("M2", "M3")]
                for part, mask in (("both", a & b), ("only_M2", a & ~b), ("only_M3", b & ~a)):
                    counts = df.loc[mask, "esci_label"].value_counts()
                    overlaps.append(
                        dict(
                            split=split,
                            part=part,
                            n=int(mask.sum()),
                            **{x: counts.get(x, 0) for x in "ESCI"},
                        )
                    )
            if dataset == "esci" and split == "validation":
                ids = pd.read_csv(folder / "handoff_b_error_cases.csv").example_id
                sample = df.loc[ids, ["query_id", "esci_label", "M2", "M3"]].copy()
                for m in ["M2", "M3"]:
                    rank = df[m].rank(method="first")
                    sample[m + "_review"] = rank.loc[ids] <= (len(df) + 4) // 5
                cases.append(sample.reset_index())
    curve = pd.DataFrame(rows)
    for key in "SCI":
        curve[key] = curve[key].astype("Int64")
    selected = pd.DataFrame(select_policies(curve))
    differences = []
    for split in ("validation", "test"):
        at20 = curve.query("dataset=='esci' and goal=='broad' and pct==20 and split==@split")
        pair = at20.set_index("model")
        delta = pair.loc["M3", ["S", "C", "I"]] - pair.loc["M2", ["S", "C", "I"]]
        for w in np.arange(0, 6.01, 0.05):
            differences.append(
                {
                    "split": split,
                    "weight": w,
                    "delta_per_1000": 1000
                    * (delta.S + delta.C + w * delta.I)
                    / pair.loc["M3", "k"],
                    "crossover": -(delta.S + delta.C) / delta.I if delta.I else np.nan,
                }
            )
    outputs = {
        "audit_overlap": pd.DataFrame(overlaps),
        "audit_budget": curve,
        "cost_sensitivity": selected,
        "business_comparison": curve[curve.pct == 20],
        "value_weights": pd.DataFrame(differences),
        "audit_cases": pd.concat(cases, ignore_index=True),
    }
    for name, df in outputs.items():
        df.to_csv(folder / f"{name}.csv", index=False, float_format="%.10f")
    print(selected.round(2).to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT)
    build(parser.parse_args().results_root)
