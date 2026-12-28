"""Render tabular rows for the main report directly from experiment CSVs."""

from argparse import ArgumentParser
from pathlib import Path

import pandas as pd

from .business_analysis import COSTS, MODELS, ROOT


def mark(s, highlight):
    return r"\tn{" + s + "}" if highlight else s


def write(file, rows):
    file.write_text(
        "".join(" & ".join(str(v) for v in r) + r"\\" + "\n" for r in rows), encoding="utf-8"
    )


def generate(t, out):
    out.mkdir(parents=True, exist_ok=True)
    datasets, results = [], []
    for label, folder in [("ESCI", t), ("Home Depot", t / "home_depot")]:
        summary = pd.read_csv(folder / "data_summary.csv").set_index("split")
        for split, name in zip(["train", "validation", "test"], ["训练", "验证", "测试"]):
            row = summary.loc[split]
            datasets.append(
                [
                    label if name == "训练" else "",
                    name,
                    *[f"{row[k]:,.0f}" for k in ["queries", "pairs", "label_1"]],
                    f"{row.positive_rate:.2%}".replace("%", r"\%"),
                ]
            )
        val = pd.read_csv(folder / "model_comparison_validation.csv").set_index("model_name")
        test = pd.read_csv(folder / "model_comparison.csv").set_index("model_name")
        for j, name in enumerate(MODELS):
            row = test.loc[name]
            results.append(
                [
                    label if not j else "",
                    f"M{j}",
                    f"{val.loc[name, 'ap']:.4f}",
                    mark(f"{row.ap:.4f}", row.ap == test.ap.max()),
                    f"{row.precision:.4f}",
                    f"{row.recall:.4f}",
                    mark(f"{row.f1:.4f}", row.f1 == test.f1.max()),
                ]
            )
    write(out / "samples.tex", datasets)
    write(out / "metrics.tex", results)

    df = pd.read_csv(t / "audit_budget.csv").query("dataset == 'esci'")
    esci = df.set_index(["split", "goal", "pct", "model"]).sort_index()
    broad = esci.loc[("test", "broad", 20)]
    special = esci.loc[("test", "I", 20)]
    mix = []
    for m in broad.index:
        r, i = broad.loc[m], special.loc[m]
        mix.append(
            [
                m,
                f"{r.positive_selected:,}",
                f"{r.S:,.0f}",
                f"{r.C:,.0f}",
                mark(f"{i.hits:,}", i.hits == special.hits.max()),
                mark(f"{r.hits:,}", r.hits == broad.hits.max()),
                mark(f"{r.precision * 100:.2f}" + r"\%", r.hits == broad.hits.max()),
                mark(f"{i.precision * 100:.2f}" + r"\%", i.hits == special.hits.max()),
            ]
        )
    write(out / "composition.tex", mix)
    counts, cumulative = [], []
    for pct in (1, 5, 10, 20, 30):
        v = esci.loc[("validation", "I", pct)]
        p = esci.loc[("test", "I", pct)]
        m = esci.loc[("test", "broad", pct, "M3")]
        counts.append(
            [
                str(pct) + r"\%",
                *[f"{v.loc[k, 'hits']:,}" for k in ["M2", "M3"]],
                f"{m.k:,}",
                *[
                    mark(f"{p.loc[k, 'hits']:,}", p.loc[k, "hits"] == p.hits.max())
                    for k in ["M2", "M3"]
                ],
            ]
        )
        cumulative.append(
            [
                str(pct) + r"\%",
                f"{m.k:,}",
                f"{m.hits:,}",
                f"{m.I:,.0f}",
                *[
                    f"{100 * m[k]:.2f}" + r"\%"
                    for k in ["precision", "recall", "false_review_rate"]
                ],
            ]
        )
    write(out / "special.tex", counts)
    write(out / "cumulative.tex", cumulative)

    cost = (
        pd.read_csv(t / "cost_sensitivity.csv").query("dataset == 'esci'").set_index(["goal", "c"])
    )
    policies = []
    for c in COSTS:
        row = [str(c)]
        for g in ("broad", "I"):
            s = cost.loc[(g, c)]
            strategy = f"{s.model} / {s.pct}" + r"\%" if s.pct else "不审核"
            row += [strategy, mark(f"{s.savings_per_1000:,.2f}", g == "I" and c == 2)]
        policies.append(row)
    write(out / "policy.tex", policies)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--results-root", type=Path, default=ROOT)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    generate(a.results_root / "tables", a.out or a.results_root / "tex_tables")
