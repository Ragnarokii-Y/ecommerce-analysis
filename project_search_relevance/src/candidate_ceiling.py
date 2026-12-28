"""Compute a label-informed upper bound on replacements in train BM25 top five."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

PROJECT = Path(__file__).resolve().parents[1]


def calculate(folder):
    x = pd.read_parquet(folder / "features_train.parquet", columns=["example_id", "bm25_score"])
    y = pd.read_parquet(
        folder / "labels_train.parquet", columns=["example_id", "query_id", "esci_label"]
    )
    data = x.merge(y, on="example_id", validate="one_to_one")
    if len(data) != len(x) or len(data) != len(y):
        raise ValueError("Train labels and features differ")
    data["e"] = data.esci_label.eq("E")
    data = data.sort_values(["query_id", "bm25_score", "example_id"], ascending=[True, False, True])
    top = data.groupby("query_id").head(5)
    counts = top.groupby("query_id").e.agg(["sum", "size"])
    outside_e = data.groupby("query_id").e.sum() - counts["sum"]
    gaps = counts["size"] - counts["sum"]
    possible = pd.concat([gaps, outside_e], axis=1).min(axis=1).sum()
    return {
        "queries": len(counts),
        "slots": len(top),
        "non_e": gaps.sum(),
        "replaceable": possible,
        "share": possible / gaps.sum(),
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--handoff", type=Path, default=PROJECT / "data/processed/handoff_56")
    result = calculate(parser.parse_args().handoff)
    print(result)
    pd.DataFrame([result]).to_csv(PROJECT / "results/tables/candidate_ceiling.csv", index=False)
