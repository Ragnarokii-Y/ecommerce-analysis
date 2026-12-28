"""Paired query-cluster bootstrap of fixed ESCI scores, with fresh top-K in every draw."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import pandas as pd

from .business_analysis import ROOT, load_scores


def count_targets(sorted_clusters, targets, multiplicity, k):
    """Count in a weighted prefix, taking only part of the last row if necessary."""
    w = multiplicity[sorted_clusters]
    end = np.cumsum(w)
    last = np.searchsorted(end, k, side="left")
    extra = end[last] - k
    return (w[: last + 1] @ targets[: last + 1]) - extra * targets[last]


def bootstrap(root=ROOT, rounds=10000, seed=42):
    data = load_scores(root, "esci", "test")
    _, group = np.unique(data.query_id.to_numpy(), return_inverse=True)
    sizes = np.bincount(group)
    q = len(sizes)
    targets = np.column_stack([data.y_true.eq(0), data.esci_label.eq("I")]).astype(np.int64)
    orders = [np.argsort(data[m].to_numpy(), kind="stable") for m in ("M2", "M3")]
    sorted_rows = [(group[o], targets[o]) for o in orders]
    rng = np.random.default_rng(seed)

    def measure(mult):
        n = int(sizes @ mult)
        k = (n + 4) // 5
        a, b = [count_targets(g, t, mult, k) for g, t in sorted_rows]
        # Extra diagnostic: uncertainty in net savings per 1,000 candidates at c=2.
        small = (n + 99) // 100
        hit = count_targets(*sorted_rows[1], mult, small)[1]
        return [*list(100 * (b - a) / k), 1000 * (2 * hit - small) / n]

    observed = measure(np.ones(q, dtype=np.int64))
    draws = np.asarray(
        [measure(np.bincount(rng.integers(q, size=q), minlength=q)) for _ in range(rounds)]
    )
    low, high = np.quantile(draws, [0.025, 0.975], axis=0)
    report = pd.DataFrame(
        {
            "metric": ["broad_pp_M3_minus_M2", "I_pp_M3_minus_M2", "M3_I_1pct_c2_saving_per_1000"],
            "seed": seed,
            "rounds": rounds,
            "queries": q,
            "estimate": observed,
            "lower_95": low,
            "upper_95": high,
        }
    )
    report.to_csv(root / "tables/query_bootstrap.csv", index=False, float_format="%.9f")
    print(report.to_string(index=False))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT)
    parser.add_argument("--rounds", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    bootstrap(args.results_root, args.rounds, args.seed)
