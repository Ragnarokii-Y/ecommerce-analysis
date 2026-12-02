"""Prepare ESCI pairs and publish the frozen query-level splits."""

import argparse
import csv
import html
import random
import re
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml


PRODUCT_KEY = ["product_id", "product_locale"]
PAIR_KEY = ["query_id", *PRODUCT_KEY]
EXAMPLE_COLUMNS = ["example_id", "query_id", *PRODUCT_KEY, "query", "esci_label", "small_version", "split"]
OPTIONAL_FIELDS = {
    "product_description": "description_missing",
    "product_bullet_point": "bullet_missing",
    "product_brand": "brand_missing",
    "product_color": "color_missing",
}
PRODUCT_COLUMNS = [*PRODUCT_KEY, "product_title", *OPTIONAL_FIELDS]
MANIFEST_INPUT = ["example_id", "query_id", "product_id", "official_split"]
LABELS = ("E", "S", "C", "I")
SPLITS = ("train", "validation", "test")
HTML_MARKUP = re.compile(
    r'''<!--.*?-->|<!DOCTYPE\s+[^<>]*>|</?[A-Za-z][A-Za-z0-9:-]*(?=[\s/>])(?:"[^"]*"|'[^']*'|[^<>"'])*>''',
    re.IGNORECASE | re.DOTALL,
)
SPACE = re.compile(r"\s+")


def record(quality, stage, metric, count, denominator=None):
    quality.append({
        "stage": stage,
        "metric": metric,
        "count": int(count),
        "denominator": denominator,
        "rate": round(int(count) / denominator, 8) if denominator else None,
    })


def pair_distribution(pairs):
    counts = pairs["esci_label"].value_counts()
    return {
        "pairs": len(pairs),
        "queries": pairs["query_id"].nunique(),
        "product_keys": len(pairs[PRODUCT_KEY].drop_duplicates()),
        **{f"label_{label}": int(counts.get(label, 0)) for label in LABELS},
    }


def record_distribution(quality, stage, pairs):
    for metric, count in pair_distribution(pairs).items():
        denominator = len(pairs) if metric.startswith("label_") else None
        record(quality, stage, metric, count, denominator)


def clean_text(value):
    if not isinstance(value, str):
        return ""
    decoded = html.unescape(value)
    return SPACE.sub(" ", HTML_MARKUP.sub(" ", decoded)).strip()


def read_examples(path, locale, small_version, quality):
    examples = pq.read_table(path, columns=EXAMPLE_COLUMNS).to_pandas(types_mapper=pd.ArrowDtype)
    record_distribution(quality, "raw_examples", examples)
    mask = examples["product_locale"].eq(locale) & examples["small_version"].eq(small_version)
    pairs = examples.loc[mask].drop(columns="small_version").rename(columns={"split": "official_split"})
    if pairs.empty:
        raise ValueError(f"No pairs for product_locale={locale!r}, small_version={small_version!r}")
    record_distribution(quality, "scoped_examples", pairs)
    record(quality, "scoped_examples", "out_of_scope_rows", len(examples) - len(pairs), len(examples))

    identity = ["example_id", *PAIR_KEY]
    issues = {
        "missing_pair_identity_rows": pairs[identity].isna().any(axis=1).sum(),
        "duplicate_example_id_rows": pairs["example_id"].duplicated().sum(),
        "invalid_label_rows": (~pairs["esci_label"].isin(LABELS)).sum(),
        "invalid_official_split_rows": (~pairs["official_split"].isin(("train", "test"))).sum(),
    }
    for metric, count in issues.items():
        record(quality, "scoped_examples", metric, count, len(pairs))
    if any(issues.values()):
        raise ValueError(f"Invalid ESCI pair identities, labels or splits: {issues}")
    return pairs


def read_products(path, pairs, locale, quality):
    product_ids = pa.array(pairs["product_id"].unique(), type=pa.string())
    selected_batches = []
    with pq.ParquetFile(path) as file:
        keys = file.read(columns=PRODUCT_KEY).to_pandas(types_mapper=pd.ArrowDtype)
        record(quality, "raw_products", "rows", len(keys))
        record(quality, "raw_products", "duplicate_key_excess_rows", keys.duplicated().sum(), len(keys))
        record(quality, "raw_products", "missing_key_rows", keys.isna().any(axis=1).sum(), len(keys))
        del keys

        for batch in file.iter_batches(batch_size=16_384, columns=PRODUCT_COLUMNS):
            selected = pc.and_(
                pc.equal(batch.column("product_locale"), locale),
                pc.is_in(batch.column("product_id"), value_set=product_ids),
            )
            selected_batches.append(batch.filter(selected))
    if not selected_batches:
        raise ValueError("ESCI product table contains no rows")
    products = pa.Table.from_batches(selected_batches).to_pandas(types_mapper=pd.ArrowDtype)
    record(quality, "scoped_products", "rows", len(products))
    record(quality, "scoped_products", "duplicate_key_excess_rows", products.duplicated(PRODUCT_KEY).sum(), len(products))

    distinct_rows = products.drop_duplicates()
    conflicting = distinct_rows.duplicated(PRODUCT_KEY, keep=False)
    record(quality, "scoped_products", "exact_duplicate_rows_removed", len(products) - len(distinct_rows), len(products))
    record(quality, "scoped_products", "conflicting_keys_excluded", len(distinct_rows.loc[conflicting, PRODUCT_KEY].drop_duplicates()))
    products = distinct_rows.loc[~conflicting].copy()
    del selected_batches, distinct_rows

    products["title_clean"] = products["product_title"].map(clean_text).astype("string[pyarrow]")
    body_parts = {}
    for column, flag in OPTIONAL_FIELDS.items():
        normalized = products[column].map(clean_text).astype("string[pyarrow]")
        products[flag] = normalized.eq("")
        products[column] = products[column].astype("string[pyarrow]").fillna("")
        if column in ("product_bullet_point", "product_description"):
            body_parts[column] = normalized
    products["body_clean"] = (
        body_parts["product_bullet_point"] + " " + body_parts["product_description"]
    ).str.strip()
    products["body_missing"] = products["body_clean"].eq("")
    return products


def record_overlap(quality, stage, pairs):
    for key, metric in ((["query_id"], "cross_split_queries"), (PAIR_KEY, "cross_split_pairs")):
        membership = pairs[[*key, "official_split"]].drop_duplicates()
        record(quality, stage, metric, membership.duplicated(key).sum())


def remove_pair_conflicts(pairs, quality):
    duplicates = pairs.loc[pairs.duplicated(PAIR_KEY, keep=False), [*PAIR_KEY, "esci_label"]]
    record(quality, "quality_checks", "duplicate_pair_keys", len(duplicates[PAIR_KEY].drop_duplicates()))
    keys = duplicates.groupby(PAIR_KEY, sort=False)["esci_label"].nunique()
    conflict_keys = keys[keys.gt(1)].index
    conflicts = pd.MultiIndex.from_frame(pairs[PAIR_KEY]).isin(conflict_keys)
    record(quality, "quality_checks", "conflicting_pair_keys", len(conflict_keys))
    record(quality, "filtering", "conflicting_pair_rows_removed", conflicts.sum(), len(pairs))
    return pairs.loc[~conflicts]


def clean_pairs(pairs, products, quality):
    record_overlap(quality, "before_deduplication", pairs)
    joined = pairs.merge(products, on=PRODUCT_KEY, how="left", validate="many_to_one", indicator=True)
    if len(joined) != len(pairs):
        raise ValueError(f"Product join changed the pair count from {len(pairs)} to {len(joined)}")
    record(quality, "join", "pairs_before", len(pairs))
    record(quality, "join", "pairs_after", len(joined))
    matched = joined["_merge"].eq("both")
    record(quality, "join", "unmatched_rows", (~matched).sum(), len(joined))

    valid = remove_pair_conflicts(joined, quality)
    available = valid["_merge"].eq("both")
    record(quality, "filtering", "unmatched_rows_removed", (~available).sum(), len(valid))
    valid = valid.loc[available].drop(columns="_merge")
    valid["query_clean"] = valid["query"].map(clean_text).astype("string[pyarrow]")
    blank_query = valid["query_clean"].eq("")
    blank_title = valid["title_clean"].eq("")
    record(quality, "quality_checks", "blank_query_rows", blank_query.sum(), len(valid))
    record(quality, "quality_checks", "blank_title_rows", blank_title.sum(), len(valid))
    record(quality, "filtering", "blank_query_or_title_rows_removed", (blank_query | blank_title).sum(), len(valid))
    valid = valid.loc[~(blank_query | blank_title)]

    # Keep an official test row when both splits contain an otherwise equivalent pair.
    split_priority = valid["official_split"].map({"test": 0, "train": 1})
    ordered = valid.assign(_split_priority=split_priority).sort_values(["_split_priority", "example_id"])
    unique = ordered.drop_duplicates(PAIR_KEY).drop(columns="_split_priority")
    record(quality, "filtering", "same_label_duplicate_rows_removed", len(valid) - len(unique), len(valid))
    result = unique.sort_values("example_id", ignore_index=True)
    if result.empty:
        raise ValueError("No usable pairs remain after ESCI cleaning")
    result["y_true"] = result["esci_label"].eq("E").astype("int8")

    record_distribution(quality, "clean_pairs", result)
    for split, split_pairs in result.groupby("official_split", sort=True):
        record_distribution(quality, f"clean_official_{split}", split_pairs)
    for flag in [*OPTIONAL_FIELDS.values(), "body_missing"]:
        record(quality, "clean_pairs", flag, result[flag].sum(), len(result))
    record_overlap(quality, "clean_pairs", result)
    return result


@contextmanager
def stage_outputs(*destinations):
    with ExitStack() as cleanup:
        staged_paths = []
        for destination in destinations:
            destination.parent.mkdir(parents=True, exist_ok=True)
            folder = cleanup.enter_context(TemporaryDirectory(dir=destination.parent))
            staged_paths.append(Path(folder) / destination.name)
        yield staged_paths
        for staged, destination in zip(staged_paths, destinations, strict=True):
            staged.replace(destination)


def write_outputs(pairs, quality, pairs_path, quality_path):
    with stage_outputs(quality_path, pairs_path) as (staged_quality, staged_pairs):
        pairs.to_parquet(staged_pairs, index=False, engine="pyarrow", compression="zstd")
        with staged_quality.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["stage", "metric", "count", "denominator", "rate"])
            writer.writeheader()
            writer.writerows(quality)


def sample_queries(query_ids, size, seed):
    return random.Random(seed).sample(sorted(query_ids), size)


def create_split_manifest(pairs, settings):
    if pairs.isna().any().any() or not pairs["example_id"].is_unique:
        raise ValueError("Pair identifiers and official split must be present, with unique example_id values")
    if set(pairs["official_split"]) != {"train", "test"}:
        raise ValueError("Clean pairs must include only official train and test, with both present")

    membership = pairs[["query_id", "official_split"]].drop_duplicates()
    overlap = membership["query_id"].duplicated().sum()
    if overlap:
        raise ValueError(f"Official train and test share {overlap:,} query_id values. Resolve the overlap before splitting")

    official_train = membership.loc[membership["official_split"].eq("train"), "query_id"].tolist()
    fraction = settings["validation_query_fraction"]
    if not 0 < fraction < 1 or len(official_train) < 2:
        raise ValueError("Validation requires a fraction between 0 and 1 and at least two official train queries")
    validation_size = max(1, min(len(official_train) - 1, round(len(official_train) * fraction)))
    validation_queries = sample_queries(official_train, validation_size, settings["seed"])
    split = pairs["official_split"].where(~pairs["query_id"].isin(validation_queries), "validation")
    return pairs.assign(split=split).sort_values("example_id", ignore_index=True)


def create_development_samples(source, manifest, settings):
    sample_sizes = {
        "train": settings["train_sample_queries"],
        "validation": settings["validation_sample_queries"],
    }
    query_selection = {}
    for split, size in sample_sizes.items():
        available = manifest.loc[manifest["split"].eq(split), "query_id"].unique().tolist()
        if not 1 <= size <= len(available):
            raise ValueError(f"Requested {size} development queries in {split} with {len(available)} available")
        query_selection[split] = sample_queries(available, size, settings["seed"])

    query_ids = pa.array(
        query_selection["train"] + query_selection["validation"],
        type=source.schema_arrow.field("query_id").type,
    )
    batches = []
    for batch in source.iter_batches(batch_size=16_384):
        selected = batch.filter(pc.is_in(batch.column("query_id"), value_set=query_ids))
        if selected.num_rows:
            batches.append(selected)
    rows = pa.Table.from_batches(batches, schema=source.schema_arrow).to_pandas(types_mapper=pd.ArrowDtype)

    samples = {}
    for split, selected_queries in query_selection.items():
        selected_rows = rows.loc[rows["query_id"].isin(selected_queries)]
        sample = selected_rows.assign(split=split).sort_values("example_id", ignore_index=True)
        expected_ids = manifest.loc[manifest["query_id"].isin(selected_queries), "example_id"]
        if not sample["example_id"].equals(expected_ids.reset_index(drop=True)):
            raise ValueError(f"Development {split} does not contain every selected query's pairs")
        if sample["y_true"].isna().any() or set(sample["y_true"]) != {0, 1}:
            raise ValueError(f"Development {split} must contain both binary labels")
        samples[split] = sample
    return samples


def run_split(project, data, settings):
    pairs_path = project / data["clean_pairs"]
    manifest_path = project / data["split_manifest"]
    sample_train_path = project / data["sample_train"]
    sample_validation_path = project / data["sample_validation"]
    protected_keys = ("examples", "products", "quality_report", "summary_report", *(f"pairs_{split}" for split in SPLITS))
    protected_paths = [pairs_path, *(project / data[key] for key in protected_keys if key in data)]
    outputs = {path.resolve() for path in (manifest_path, sample_train_path, sample_validation_path)}
    if len(outputs) != 3 or any(path.resolve() in outputs for path in protected_paths):
        raise ValueError("Split output paths must be distinct from each other and existing build artifact paths")

    with pq.ParquetFile(pairs_path) as source:
        pairs = source.read(columns=MANIFEST_INPUT).to_pandas(types_mapper=pd.ArrowDtype)
        manifest = create_split_manifest(pairs, settings)
        samples = create_development_samples(source, manifest, settings)

    with stage_outputs(sample_train_path, sample_validation_path, manifest_path) as (train, validation, assignments):
        samples["train"].to_parquet(train, index=False, engine="pyarrow", compression="zstd")
        samples["validation"].to_parquet(validation, index=False, engine="pyarrow", compression="zstd")
        manifest.to_csv(assignments, index=False)

    for split in SPLITS:
        subset = manifest.loc[manifest["split"].eq(split)]
        print(f"{split}: {subset['query_id'].nunique():,} queries, {len(subset):,} pairs")
    for split, sample in samples.items():
        print(f"Development {split}: {sample['query_id'].nunique():,} queries, {len(sample):,} pairs")


def read_frozen_assignments(pairs, path):
    fields = [*MANIFEST_INPUT, "split"]
    types = dict.fromkeys(fields, "string")
    types.update(example_id="int64", query_id="int64")
    manifest = pd.read_csv(path, usecols=fields, dtype=types, keep_default_na=False)
    if len(manifest) != len(pairs) or not manifest["example_id"].is_unique or not pairs["example_id"].is_unique:
        raise ValueError("The frozen manifest and clean pairs must have one row per example_id and equal row counts")

    assignments = manifest.set_index("example_id").reindex(pairs["example_id"]).reset_index(drop=True)
    if assignments["split"].isna().any():
        raise ValueError("The frozen manifest is missing one or more clean example_id values")
    for column in MANIFEST_INPUT[1:]:
        if not pairs[column].eq(assignments[column]).fillna(False).all():
            raise ValueError(f"The frozen manifest disagrees with clean pairs on {column}")

    split = assignments["split"]
    official = pairs["official_split"]
    if set(split) != set(SPLITS) or set(official) != {"train", "test"}:
        raise ValueError("The clean table and frozen manifest contain invalid or empty splits")
    if not split.eq("test").eq(official.eq("test")).all():
        raise ValueError("The frozen manifest must assign exactly the official test pairs to test")
    membership = pd.DataFrame({"query_id": pairs["query_id"], "split": split}).drop_duplicates()
    if membership["query_id"].duplicated().any():
        raise ValueError("A query_id appears in multiple frozen splits")
    return split


def summarize_frozen_splits(pairs):
    counts = []
    for split in (*SPLITS, "all"):
        subset = pairs if split == "all" else pairs.loc[pairs["split"].eq(split)]
        distribution = pair_distribution(subset)
        positives = distribution["label_E"]
        counts.append({
            "split": split,
            **distribution,
            "label_1": positives,
            "label_0": len(subset) - positives,
            "positive_rate": round(positives / len(subset), 8),
        })
    return pd.DataFrame.from_records(counts)


def write_frozen_parquets(source, assignments, outputs, summary):
    schema = source.schema_arrow.remove_metadata().append(pa.field("split", pa.large_string()))
    with ExitStack() as context:
        writers = {
            split: context.enter_context(pq.ParquetWriter(path, schema, compression="zstd"))
            for split, path in outputs.items()
        }
        offset = 0
        for batch in source.iter_batches(batch_size=16_384):
            stop = offset + batch.num_rows
            split_values = pa.array(assignments.iloc[offset:stop], type=pa.large_string())
            tagged = batch.append_column("split", split_values)
            for split, writer in writers.items():
                selected = tagged.filter(pc.equal(split_values, split))
                if selected.num_rows:
                    writer.write_batch(selected)
            offset = stop

    expected_counts = summary.set_index("split")["pairs"]
    for split, path in outputs.items():
        if pq.read_metadata(path).num_rows != expected_counts[split]:
            raise ValueError(f"The written {split} Parquet row count differs from the frozen split")


def run_publish(project, data):
    clean_path = project / data["clean_pairs"]
    manifest_path = project / data["split_manifest"]
    paths = {split: project / data[f"pairs_{split}"] for split in SPLITS}
    summary_path = project / data["summary_report"]
    protected_keys = ("examples", "products", "quality_report", "sample_train", "sample_validation")
    protected = {clean_path.resolve(), manifest_path.resolve()}
    protected.update((project / data[key]).resolve() for key in protected_keys if key in data)
    outputs = {path.resolve() for path in (*paths.values(), summary_path)}
    if len(outputs) != len(paths) + 1 or outputs & protected:
        raise ValueError("Formal output paths must be distinct from each other and existing build artifacts")

    columns = [*MANIFEST_INPUT, "product_locale", "esci_label", "y_true"]
    with pq.ParquetFile(clean_path) as source:
        pairs = source.read(columns=columns).to_pandas(types_mapper=pd.ArrowDtype)
        assignments = read_frozen_assignments(pairs, manifest_path)
        valid_labels = pairs["esci_label"].isin(LABELS) & pairs["y_true"].eq(pairs["esci_label"].eq("E").astype("int8"))
        if not valid_labels.fillna(False).all():
            raise ValueError("Clean pairs must have E=1 and S/C/I=0")
        summary = summarize_frozen_splits(pairs.assign(split=assignments))
        with stage_outputs(*paths.values(), summary_path) as staged:
            staged_parquets = dict(zip(paths, staged[:-1], strict=True))
            write_frozen_parquets(source, assignments, staged_parquets, summary)
            summary.to_csv(staged[-1], index=False)

    for row in summary.itertuples(index=False):
        print(f"{row.split}: {row.queries:,} queries, {row.pairs:,} pairs, {row.label_1:,} positive")
    print(f"Formal summary → {data['summary_report']}")


def run_clean(project, data):
    examples_path = project / data["examples"]
    products_path = project / data["products"]
    pairs_path = project / data["clean_pairs"]
    quality_path = project / data["quality_report"]
    if len({path.resolve() for path in (examples_path, products_path, pairs_path, quality_path)}) != 4:
        raise ValueError("Raw input and generated output paths must be distinct")

    locale = data["product_locale"]
    quality = []
    pairs = read_examples(examples_path, locale, data["small_version"], quality)
    products = read_products(products_path, pairs, locale, quality)
    result = clean_pairs(pairs, products, quality)
    write_outputs(result, quality, pairs_path, quality_path)
    print(f"Clean pairs: {len(result):,} / {len(pairs):,} → {data['clean_pairs']}")
    print(f"Quality checks → {data['quality_report']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--stage", choices=("clean", "split", "publish"), default="clean")
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)

    project = args.config.resolve().parent
    if args.stage == "split":
        run_split(project, config["data"], config["split"])
    elif args.stage == "publish":
        run_publish(project, config["data"])
    else:
        run_clean(project, config["data"])


if __name__ == "__main__":
    main()
