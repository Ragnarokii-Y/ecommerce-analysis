"""Publish a completed Home Depot run using project-relative feature paths."""

import argparse
import json
from pathlib import Path
from shutil import copy2

from .business_analysis import MODELS


def publish(staging, project):
    folders = ("tables", "predictions", "models")
    missing = [
        p
        for p in [
            "results/models/feature_columns.json",
            "results/tables/model_comparison.csv",
            "results/tables/model_comparison_validation.csv",
            *[
                f"results/predictions/{m}_{split}.parquet"
                for m in MODELS
                for split in ("test", "validation")
            ],
            "features/features_train.parquet",
            "features/features_validation.parquet",
            "features/features_test.parquet",
        ]
        if not (staging / p).is_file()
    ]
    if missing:
        raise FileNotFoundError("Incomplete Home Depot run: " + ", ".join(missing))
    dest = project / "data/processed/home_depot"
    dest.mkdir(parents=True, exist_ok=True)
    for f in (staging / "features").glob("features_*.parquet"):
        copy2(f, dest / f.name)
    for folder in folders:
        target = project / "results" / folder / "home_depot"
        target.mkdir(parents=True, exist_ok=True)
        for f in (staging / "results" / folder).iterdir():
            if f.name == "feature_columns.json":
                spec = json.loads(f.read_text(encoding="utf-8"))
                for split, files in spec["files"].items():
                    files["features"] = f"data/processed/home_depot/features_{split}.parquet"
                (target / f.name).write_text(
                    json.dumps(spec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
                )
            elif f.is_file():
                copy2(f, target / f.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--staging", type=Path, default=Path("_hd_out"))
    publish(p.parse_args().staging, Path(__file__).resolve().parents[1])
