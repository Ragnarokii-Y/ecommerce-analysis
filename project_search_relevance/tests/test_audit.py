"""Checks against the released pairs, with an independent top-K calculation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from src.business_analysis import BUDGETS, MODELS, ROOT, load_scores, select_policies
from src.publish_home_depot import publish
from src.query_bootstrap import count_targets


class TestReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tables = ROOT / "tables"
        cls.curve = pd.read_csv(cls.tables / "audit_budget.csv")

    def test_every_grid_cell_matches_predictions(self):
        for (dataset, split), rows in self.curve.groupby(["dataset", "split"]):
            frame = load_scores(ROOT, dataset, split)
            for model, results in rows.groupby("model"):
                ranked = frame.sort_values([model, "example_id"])
                for r in results[results.pct.isin(BUDGETS)].itertuples():
                    k = int(np.ceil(len(frame) * r.pct / 100))
                    selected = ranked.iloc[:k]
                    hits = (
                        selected.y_true.eq(0) if r.goal == "broad" else selected.esci_label.eq("I")
                    ).sum()
                    self.assertEqual((r.k, r.hits), (k, hits))
                    self.assertEqual(r.missed + r.hits, r.targets)
                    self.assertAlmostEqual(
                        r.false_review_rate, (k - hits) / (len(frame) - r.targets)
                    )
                    if k:
                        self.assertAlmostEqual(r.precision, hits / k)
                    else:
                        self.assertTrue(np.isnan(r.precision))

    def test_esci_composition(self):
        x = self.curve.query("dataset=='esci'")
        self.assertTrue((x.S + x.C + x.I + x.positive_selected == x.k).all())
        self.assertFalse((self.curve.query("dataset=='home_depot'").goal == "I").any())
        for split in ("validation", "test"):
            overlap = (
                pd.read_csv(self.tables / "audit_overlap.csv")
                .query("split==@split")
                .set_index("part")
            )
            for m in ("M2", "M3"):
                r = x.query("model==@m and split==@split and pct==20 and goal=='broad'").iloc[0]
                selected = overlap.loc["both"] + overlap.loc["only_" + m]
                self.assertEqual(
                    (r.k, r.I, r.S, r.C), (selected.n, selected.I, selected.S, selected.C)
                )

    def test_no_test_set_selection(self):
        expected = pd.DataFrame(select_policies(self.curve))
        changed = self.curve.copy()
        changed.loc[changed.split == "test", ["missed", "hits"]] = 0
        after = pd.DataFrame(select_policies(changed))
        pd.testing.assert_frame_equal(expected[["pct", "model"]], after[["pct", "model"]])
        self.assertTrue(expected[expected.c == 1].pct.eq(0).all())
        s = expected.query("dataset=='esci' and goal=='I' and c==2").iloc[0]
        self.assertEqual((s.model, s.pct, s.test_cost, s.zero_cost), ("M3", 1, 60340, 60662))

    def test_home_depot_publication(self):
        with TemporaryDirectory() as temp:
            base = Path(temp)
            staging, project = base / "inputs", base / "out"
            with self.assertRaises(FileNotFoundError):
                publish(staging, project)
            self.assertFalse(project.exists())
            for d in ("features", "results/tables", "results/predictions", "results/models"):
                (staging / d).mkdir(parents=True)
            spec = json.loads(
                (ROOT / "models/home_depot/feature_columns.json").read_text(encoding="utf-8")
            )
            for split, paths in spec["files"].items():
                f = staging / f"features/features_{split}.parquet"
                f.touch()
                paths["features"] = str(f.resolve())
            (staging / "results/models/feature_columns.json").write_text(
                json.dumps(spec), encoding="utf-8"
            )
            for s in ("test", "validation"):
                for m in MODELS:
                    (staging / f"results/predictions/{m}_{s}.parquet").touch()
            for suffix in ("", "_validation"):
                (staging / f"results/tables/model_comparison{suffix}.csv").touch()
            publish(staging, project)
            new = json.loads(
                (project / "results/models/home_depot/feature_columns.json").read_text(
                    encoding="utf-8"
                )
            )
            for paths in new["files"].values():
                self.assertFalse(Path(paths["features"]).is_absolute())
                self.assertTrue((project / paths["features"]).is_file())

    def test_weighted_prefix_equals_replication(self):
        df = load_scores(ROOT, "esci", "test").sort_values(["M3", "example_id"]).iloc[:2000]
        _, groups = np.unique(df.query_id, return_inverse=True)
        targets = np.column_stack([df.y_true.eq(0), df.esci_label.eq("I")]).astype(int)
        mult = np.arange(groups.max() + 1) % 4
        repeated = np.repeat(targets, mult[groups], axis=0)
        for k in (1, 2, 13, 200, len(repeated)):
            np.testing.assert_array_equal(
                count_targets(groups, targets, mult, k), repeated[:k].sum(axis=0)
            )


if __name__ == "__main__":
    unittest.main()
