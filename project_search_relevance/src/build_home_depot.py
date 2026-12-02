"""Build labelled Home Depot pairs for local query-grouped evaluation."""

import argparse
import csv
from pathlib import Path
from unicodedata import normalize

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .build_data import SPLITS, clean_text, record, sample_queries, stage_outputs


PRODUCT = "product_uid"
PAIR_KEY = ["query_group", PRODUCT]
BRAND = "mfg brand name"
COLOR_FIELDS = ("color/finish", "color", "color family", "color/finish family")
TEXT_FLAGS = {
    "product_description": "description_missing",
    "product_bullet_point": "bullet_missing",
    "product_brand": "brand_missing",
    "product_color": "color_missing",
}
PAIR_SCHEMA = pa.schema([
    ("example_id", pa.int64()),
    ("query_id", pa.int64()),
    ("product_id", pa.string()),
    ("product_locale", pa.string()),
    ("query", pa.string()),
    ("esci_label", pa.string()),
    ("official_split", pa.string()),
    ("product_title", pa.string()),
    ("product_description", pa.large_string()),
    ("product_bullet_point", pa.large_string()),
    ("product_brand", pa.large_string()),
    ("product_color", pa.large_string()),
    ("title_clean", pa.large_string()),
    *((flag, pa.bool_()) for flag in TEXT_FLAGS.values()),
    ("body_clean", pa.large_string()),
    ("body_missing", pa.bool_()),
    ("query_clean", pa.large_string()),
    ("y_true", pa.int8()),
    ("split", pa.large_string()),
    ("query_group", pa.large_string()),
    ("relevance", pa.float64()),
])
MANIFEST_COLUMNS = ["example_id", "query_id", "product_id", "official_split", "split", "query_group"]


def group_key(text):
    return " ".join(normalize("NFKC", text).casefold().split())


def read_labelled_pairs(path, encoding, quality):
    rows = pd.read_csv(
        path, encoding=encoding, keep_default_na=False,
        dtype={"id": "Int64", PRODUCT: "Int64", "relevance": "string"},
        na_values={"id": [""], PRODUCT: [""]},
    ).rename(columns={"id": "example_id", "search_term": "query"})
    total = len(rows)
    record(quality, "raw_train", "pairs", total)
    record(quality, "raw_train", "raw_queries", rows["query"].nunique())
    record(quality, "raw_train", "products", rows[PRODUCT].nunique())
    if rows["example_id"].isna().any() or not rows["example_id"].is_unique:
        raise ValueError("Home Depot train.csv must have present and unique id values")

    rows["relevance"] = pd.to_numeric(rows["relevance"], errors="coerce").astype("float64")
    rows["query_clean"] = rows["query"].map(clean_text)
    rows["query_group"] = rows["query_clean"].map(group_key)
    rows["title_clean"] = rows["product_title"].map(clean_text)
    invalid = pd.DataFrame({
        "invalid_product_key_rows": ~rows[PRODUCT].gt(0).fillna(False),
        "invalid_relevance_rows": ~rows["relevance"].between(1, 3),
        "empty_query_rows": rows["query_group"].eq(""),
        "empty_title_rows": rows["title_clean"].eq(""),
    })
    for metric in invalid:
        record(quality, "pair_cleanup", metric, invalid[metric].sum(), total)
    rejected = invalid.any(axis=1)
    record(quality, "pair_cleanup", "invalid_rows_removed", rejected.sum(), total)
    valid = rows.loc[~rejected]

    duplicates = valid.loc[valid.duplicated(PAIR_KEY, keep=False)]
    record(quality, "pair_cleanup", "duplicate_normalized_pair_keys", len(duplicates[PAIR_KEY].drop_duplicates()))
    conflicting = valid.groupby(PAIR_KEY)["relevance"].transform("nunique").gt(1)
    record(quality, "pair_cleanup", "score_conflict_keys", len(valid.loc[conflicting, PAIR_KEY].drop_duplicates()))
    record(quality, "pair_cleanup", "score_conflict_rows_removed", conflicting.sum(), len(valid))
    usable = valid.loc[~conflicting].sort_values("example_id")
    pairs = usable.drop_duplicates(PAIR_KEY).copy()
    record(quality, "pair_cleanup", "same_score_duplicate_rows_removed", len(usable) - len(pairs), len(usable))
    if pairs.empty:
        raise ValueError("No usable Home Depot pairs remain after cleaning")
    return pairs


def unique_metadata(frame, keys, value, stage, quality):
    normalized = frame[value].map(clean_text).str.casefold()
    nonempty = frame.assign(_normalized=normalized).loc[normalized.ne("")]
    record(quality, stage, "empty_values", len(frame) - len(nonempty), len(frame))
    distinct = nonempty.sort_values(value, kind="stable").drop_duplicates([*keys, "_normalized"])
    record(quality, stage, "equivalent_rows_collapsed", len(nonempty) - len(distinct), len(nonempty))
    conflict = distinct.duplicated(keys, keep=False)
    record(quality, stage, "conflicting_keys_excluded", len(distinct.loc[conflict, keys].drop_duplicates()))
    return distinct.loc[~conflict].drop(columns="_normalized")


def read_descriptions(path, encoding, ids, quality):
    rows = pd.read_csv(
        path, encoding=encoding, keep_default_na=False,
        usecols=[PRODUCT, "product_description"],
        dtype={PRODUCT: "Int64", "product_description": "string"}, na_values={PRODUCT: [""]},
    )
    record(quality, "descriptions", "raw_rows", len(rows))
    record(quality, "descriptions", "missing_product_keys", rows[PRODUCT].isna().sum(), len(rows))
    scoped = rows.loc[rows[PRODUCT].isin(ids)]
    record(quality, "descriptions", "scoped_rows", len(scoped))
    return unique_metadata(scoped, [PRODUCT], "product_description", "descriptions", quality)


def read_attributes(path, encoding, ids, quality):
    rows = pd.read_csv(
        path, encoding=encoding, keep_default_na=False,
        usecols=[PRODUCT, "name", "value"],
        dtype={PRODUCT: "Int64", "name": "string", "value": "string"}, na_values={PRODUCT: [""]},
    )
    record(quality, "attributes", "raw_rows", len(rows))
    missing = rows[PRODUCT].isna() | rows["name"].str.strip().eq("")
    record(quality, "attributes", "missing_product_or_attribute_key_rows", missing.sum(), len(rows))
    scoped = rows.loc[~missing & rows[PRODUCT].isin(ids)].copy()
    record(quality, "attributes", "scoped_rows", len(scoped))
    del rows
    scoped["name"] = scoped["name"].str.strip().str.casefold()
    numbers = scoped["name"].str.extract(r"^bullet([0-9]+)$", expand=False).astype("Int64")
    fields = scoped.loc[scoped["name"].isin((BRAND, *COLOR_FIELDS)) | numbers.notna()].copy()
    fields["bullet_number"] = numbers.loc[fields.index]
    fields["name"] = fields["name"].where(numbers.isna(), "bullet" + numbers.astype("string"))
    record(quality, "attributes", "relevant_field_rows", len(fields))
    usable = unique_metadata(fields, [PRODUCT, "name"], "value", "attributes", quality)

    brands = usable.loc[usable["name"].eq(BRAND)].set_index(PRODUCT)["value"].rename("product_brand")
    priority = usable["name"].map({name: order for order, name in enumerate(COLOR_FIELDS)})
    colors = usable.loc[priority.notna()].assign(_priority=priority).sort_values("_priority")
    colors = colors.drop_duplicates(PRODUCT).set_index(PRODUCT)["value"].rename("product_color")
    bullet_rows = usable.loc[usable["bullet_number"].notna()].sort_values([PRODUCT, "bullet_number"])
    bullets = bullet_rows.groupby(PRODUCT)["value"].agg("\n".join).rename("product_bullet_point")
    for series in (brands, colors, bullets):
        record(quality, "attributes", f"products_with_{series.name}", len(series), len(ids))
    return pd.concat([brands, colors, bullets], axis=1).rename_axis(PRODUCT).reset_index()


def build_pairs(raw, settings, quality):
    pairs = read_labelled_pairs(raw / "train.csv.zip", settings["pairs_encoding"], quality)
    products = set(pairs[PRODUCT])
    encoding = settings["metadata_encoding"]
    descriptions = read_descriptions(raw / "product_descriptions.csv.zip", encoding, products, quality)
    attributes = read_attributes(raw / "attributes.csv.zip", encoding, products, quality)
    joined = pairs.merge(descriptions, how="left", on=PRODUCT, validate="many_to_one")
    joined = joined.merge(attributes, how="left", on=PRODUCT, validate="many_to_one")
    if len(joined) != len(pairs):
        raise ValueError("Joining Home Depot metadata changed the pair count")
    record(quality, "join", "pairs_before", len(pairs))
    record(quality, "join", "pairs_after", len(joined))

    body_parts = {}
    for column, flag in TEXT_FLAGS.items():
        raw_text = joined[column].fillna("")
        normalized = raw_text.map(clean_text)
        joined[column] = raw_text
        joined[flag] = normalized.eq("")
        record(quality, "clean_pairs", flag, joined[flag].sum(), len(joined))
        if column in ("product_bullet_point", "product_description"):
            body_parts[column] = normalized
    joined["body_clean"] = (body_parts["product_bullet_point"] + " " + body_parts["product_description"]).str.strip()
    joined["body_missing"] = joined["body_clean"].eq("")
    record(quality, "clean_pairs", "body_missing", joined["body_missing"].sum(), len(joined))
    record(quality, "clean_pairs", "pairs", len(joined))

    query_ids = {query: number for number, query in enumerate(sorted(joined["query_group"].unique()), start=1)}
    joined["query_id"] = joined["query_group"].map(query_ids)
    joined["product_id"] = joined[PRODUCT].astype("string")
    joined["product_locale"] = "us"
    joined["official_split"] = "train"
    joined["esci_label"] = pd.NA
    return joined.sort_values("example_id", ignore_index=True)


def assign_splits(pairs, settings, quality):
    queries = set(pairs["query_id"])
    validation_fraction = settings["validation_query_fraction"]
    test_fraction = settings["test_query_fraction"]
    if min(validation_fraction, test_fraction) <= 0 or validation_fraction + test_fraction >= 1:
        raise ValueError("Validation and test fractions must be positive and sum to less than one")
    validation_size = max(1, round(len(queries) * validation_fraction))
    test_size = max(1, round(len(queries) * test_fraction))
    if validation_size + test_size >= len(queries):
        raise ValueError("At least one training query must remain after holding out validation and test")

    seed = settings["seed"]
    test = sample_queries(queries, test_size, seed)
    validation = sample_queries(queries.difference(test), validation_size, seed)
    split_for_query = dict.fromkeys(queries, "train")
    split_for_query.update(dict.fromkeys(test, "test"))
    split_for_query.update(dict.fromkeys(validation, "validation"))
    pairs["split"] = pairs["query_id"].map(split_for_query)
    overlap = pairs[["query_id", "split"]].drop_duplicates()["query_id"].duplicated().sum()
    record(quality, "split", "cross_split_queries", overlap)
    if overlap:
        raise ValueError("A Home Depot query_id occurs in multiple project splits")

    threshold = float(settings["positive_relevance"])
    if not 1 < threshold <= 3:
        raise ValueError("The positive relevance threshold must be greater than 1 and at most 3")
    pairs["y_true"] = pairs["relevance"].ge(threshold).astype("int8")
    scores = pairs.loc[pairs["split"].eq("train"), "relevance"].value_counts().sort_index()
    for score, count in scores.items():
        record(quality, "train_scores", f"relevance_{score:.2f}", count, int(scores.sum()))
    return {name: pairs.loc[pairs["split"].eq(name)] for name in SPLITS}


def make_samples(formal, settings):
    samples = {}
    for name in ("train", "validation"):
        split = formal[name]
        available = split["query_id"].unique().tolist()
        size = settings[f"{name}_sample_queries"]
        if not 1 <= size <= len(available):
            raise ValueError(f"Requested {size} Home Depot {name} queries with {len(available)} available")
        selected = sample_queries(available, size, settings["seed"])
        samples[name] = split.loc[split["query_id"].isin(selected)]
    return samples


def summarize(pairs, formal, samples):
    summary = []
    groups = {**formal, "all": pairs, **{f"sample_{name}": rows for name, rows in samples.items()}}
    for name, rows in groups.items():
        if set(rows["y_true"]) != {0, 1}:
            raise ValueError(f"Home Depot {name} must contain both binary classes")
        positives = int(rows["y_true"].sum())
        summary.append({
            "split": name,
            "pairs": len(rows),
            "queries": rows["query_id"].nunique(),
            "product_keys": rows["product_id"].nunique(),
            "label_1": positives,
            "label_0": len(rows) - positives,
            "positive_rate": round(positives / len(rows), 8),
            "mean_relevance": round(rows["relevance"].mean(), 8),
        })
    return pd.DataFrame.from_records(summary)


def write_outputs(project, config, pairs, formal, samples, summary, quality):
    settings = config["home_depot"]
    processed = project / settings["processed_dir"]
    tables = project / settings["tables_dir"]
    pair_paths = {
        **{processed / f"pairs_{name}.parquet": rows for name, rows in formal.items()},
        **{processed / f"sample_{name}.parquet": rows for name, rows in samples.items()},
    }
    manifest = processed / "split_manifest.csv"
    report = tables / "data_summary.csv"
    audit = tables / "data_quality.csv"
    destinations = (*pair_paths, report, audit, manifest)
    esci = config.get("data", {})
    protected = {(project / value).resolve() for key, value in esci.items() if key not in ("product_locale", "small_version")}
    if any(path.resolve() in protected for path in destinations):
        raise ValueError("Home Depot outputs must be separate from the ESCI files")

    with stage_outputs(*destinations) as staged:
        for rows, path in zip(pair_paths.values(), staged[:len(pair_paths)], strict=True):
            table = pa.Table.from_pandas(rows, schema=PAIR_SCHEMA, preserve_index=False)
            pq.write_table(table, path, compression="zstd")
        summary.to_csv(staged[-3], index=False)
        with staged[-2].open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["stage", "metric", "count", "denominator", "rate"])
            writer.writeheader()
            writer.writerows(quality)
        pairs[MANIFEST_COLUMNS].to_csv(staged[-1], index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    args = parser.parse_args()
    with args.config.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    project = args.config.resolve().parent
    settings = config["home_depot"]
    quality = []
    pairs = build_pairs(project / settings["raw_dir"], settings, quality)
    formal = assign_splits(pairs, settings, quality)
    samples = make_samples(formal, settings)
    summary = summarize(pairs, formal, samples)
    write_outputs(project, config, pairs, formal, samples, summary, quality)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
