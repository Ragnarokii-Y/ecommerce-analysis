"""Build candidate expansion factors on the fixed ESCI development or formal splits."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .features import (
    NUMBER, bm25_weights, constraints, contains_phrase, fraction, locations, normalize,
    query_fields, read_configuration, temporary_path, text_fields, tokenize, write_json,
)


FIELD_COLUMNS = [
    "query_body_coverage", "body_idf_coverage", "body_only_idf_coverage",
    "body_exact_query_phrase", "body_unit_spec_coverage", "body_only_number_coverage",
    "semantic_body_minus_title", "brand_query_title_agreement", "color_query_title_agreement",
]
CONTEXT_COLUMNS = [
    "query_candidate_count", "bm25_query_percentile", "bm25_gap_to_query_best",
    "tfidf_query_percentile", "semantic_title_query_percentile",
    "semantic_title_gap_to_query_best", "semantic_minus_bm25_percentile",
]
NULLABLE_FIELD_COLUMNS = FIELD_COLUMNS[:7]
PAIR_COLUMNS = [
    "example_id", "query_clean", "title_clean", "body_clean", "body_missing",
    "product_brand", "product_color",
]
SCORE_COLUMNS = ["bm25_score", "tfidf_cosine", "semantic_q_title", "semantic_q_body"]


def weighted_fraction(selected, universe, idf):
    """Sum weights for overlapping terms using the original train-only IDF."""
    weights = {term: idf[term] for term in sorted(universe) if term in idf}
    numerator = sum(weight for term, weight in weights.items() if term in selected)
    return fraction(numerator, sum(weights.values()))


def field_values(query_words, query_tokens, query_constraints, title, title_tokens, body,
                 brand, color, title_semantic, body_semantic, idf):
    brand_tokens, color_tokens = text_fields(brand), text_fields(color)
    brand_agreement = contains_phrase(query_tokens, brand_tokens) and contains_phrase(
        title_tokens, brand_tokens
    )
    color_agreement = contains_phrase(query_tokens, color_tokens) and contains_phrase(
        title_tokens, color_tokens
    )
    if body is None:
        return (None,) * len(NULLABLE_FIELD_COLUMNS) + (brand_agreement, color_agreement)
    title_words = set(title_tokens)
    normalized_body = normalize(body)
    body_tokens = tuple(tokenize(normalized_body))
    body_words = set(body_tokens)
    query_numbers, _, query_specs = query_constraints
    body_numbers = set(NUMBER.findall(normalized_body)) if query_numbers else set()
    title_numbers = set(NUMBER.findall(title)) if query_numbers else set()
    body_specs = constraints(normalized_body, ())[2] if query_specs else set()
    return (
        fraction(len(query_words & body_words), len(query_words)),
        weighted_fraction(body_words, query_words, idf),
        weighted_fraction(body_words - title_words, query_words, idf),
        bool(query_tokens) and query_tokens[0] in body_words
        and contains_phrase(body_tokens, query_tokens),
        fraction(len(query_specs & body_specs), len(query_specs)),
        fraction(len(query_numbers & (body_numbers - title_numbers)), len(query_numbers)),
        body_semantic - title_semantic,
        brand_agreement,
        color_agreement,
    )


def candidate_context(source, baseline):
    columns = SCORE_COLUMNS[:3]
    groups = baseline[columns].groupby(source["query_id"].to_numpy(), sort=False)
    size = groups["bm25_score"].transform("size").to_numpy()

    def percentile(column):
        ranks = groups[column].rank(method="average").to_numpy()
        return np.divide(ranks - 1, size - 1, out=np.full(len(size), 0.5), where=size > 1)

    bm25 = percentile("bm25_score")
    tfidf = percentile("tfidf_cosine")
    semantic = percentile("semantic_q_title")
    bm25_gap = (groups["bm25_score"].transform("max").to_numpy()
                - baseline["bm25_score"].to_numpy())
    semantic_gap = (groups["semantic_q_title"].transform("max").to_numpy()
                    - baseline["semantic_q_title"].to_numpy())
    return dict(zip(CONTEXT_COLUMNS, (
        size, bm25, bm25_gap, tfidf, semantic, semantic_gap, semantic - bm25,
    ), strict=True))


def build_split(pairs_file, baseline_file, output, groups, idf, batch_size):
    from .factor_alignment import alignment_values
    from .factor_intent import intent_values

    source = pq.ParquetFile(pairs_file)
    identity = source.read(columns=["example_id", "query_id"]).to_pandas()
    baseline = pd.read_parquet(baseline_file, columns=["example_id", *SCORE_COLUMNS])
    if not identity["example_id"].is_unique:
        raise ValueError(f"Duplicate example_id in {pairs_file}.")
    if not np.array_equal(identity["example_id"].to_numpy(), baseline["example_id"].to_numpy()):
        raise ValueError(f"Baseline features do not align with {pairs_file}.")
    context = candidate_context(identity, baseline) if "candidate_context" in groups else {}
    lexical_names = list(itertools.chain.from_iterable(
        groups[name] for name in ("title_alignment", "constraint_evidence", "field_evidence")
    ))
    semantics = [baseline[column].to_numpy() for column in SCORE_COLUMNS[2:]]
    offset = 0
    pending = temporary_path(output)
    schema = pa.schema([("example_id", pa.int64())]
                       + [(name, pa.float32()) for name in [*lexical_names, *context]])
    try:
        with pq.ParquetWriter(pending, schema, compression="zstd") as writer:
            for batch in source.iter_batches(batch_size=batch_size, columns=PAIR_COLUMNS):
                raw = batch.to_pydict()
                stop = offset + batch.num_rows
                if not np.array_equal(raw["example_id"], identity["example_id"].iloc[offset:stop]):
                    raise ValueError(f"Unexpected ordering of source records in {pairs_file}.")
                records = []
                for i, values in enumerate(zip(
                    raw["query_clean"], raw["title_clean"], raw["body_clean"], raw["body_missing"],
                    raw["product_brand"], raw["product_color"], strict=True,
                ), start=offset):
                    query, title, body, no_body, brand, color = values
                    query, title = normalize(query), normalize(title)
                    query_tokens, query_words, specs, _, _ = query_fields(query)
                    title_tokens = tuple(tokenize(title))
                    fields = field_values(
                        query_words, query_tokens, specs, title, title_tokens,
                        None if no_body else body, brand, color,
                        semantics[0][i], semantics[1][i], idf,
                    )
                    records.append((
                        *alignment_values(query, title, query_tokens, title_tokens, idf),
                        *intent_values(query, title, query_tokens, title_tokens),
                        *fields,
                    ))
                arrays = [pa.array(raw["example_id"], type=pa.int64())]
                for name, values in zip(lexical_names, zip(*records, strict=True), strict=True):
                    array = np.array(values, dtype=np.float32)
                    missing = np.isnan(array)
                    if name in NULLABLE_FIELD_COLUMNS:
                        if not np.array_equal(missing, np.array(raw["body_missing"], dtype=bool)):
                            raise ValueError(f"Unexpected body evidence missingness for {name}.")
                    elif missing.any():
                        raise ValueError(f"Unexpected missing values for {name}.")
                    if np.isinf(array).any():
                        raise ValueError(f"Nonfinite values for {name}.")
                    arrays.append(pa.array(array, mask=missing, type=pa.float32()))
                for name, values in context.items():
                    array = np.asarray(values[offset:stop], dtype=np.float32)
                    if not np.isfinite(array).all():
                        raise ValueError(f"Nonfinite values for {name}.")
                    arrays.append(pa.array(array, type=pa.float32()))
                writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
                offset = stop
                if offset % (10 * batch_size) == 0:
                    print(f"{output.name}: {offset:,} rows processed.", flush=True)
        if offset != len(identity) or not offset:
            raise ValueError(f"Unexpected row count for {output}: {offset}")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"{output.name}: {offset:,} rows and {len(schema) - 1} candidate factors.", flush=True)


def execute(config_path, mode):
    from .factor_alignment import ALIGNMENT_COLUMNS
    from .factor_intent import INTENT_COLUMNS

    project, config = read_configuration(config_path)
    data_dir = project / "data/processed/factor_pool"
    if mode == "development":
        data_dir /= "development"
    _, _, models = locations(project, config, mode, "train")
    groups = {
        "title_alignment": ALIGNMENT_COLUMNS,
        "constraint_evidence": INTENT_COLUMNS,
        "field_evidence": FIELD_COLUMNS,
        "candidate_context": CONTEXT_COLUMNS,
    }
    baseline = json.loads((models / "feature_columns.json").read_text(encoding="utf-8"))["full"]
    new = list(itertools.chain.from_iterable(groups.values()))
    if len(set([*baseline, *new])) != len(baseline) + len(new):
        raise ValueError("Factor groups have duplicate columns.")
    statistics = json.loads((models / "bm25_statistics.json").read_text(encoding="utf-8"))
    idf = bm25_weights(statistics)
    for split in ("train", "validation"):
        pairs_file, baseline_file, _ = locations(project, config, mode, split)
        build_split(pairs_file, baseline_file, data_dir / f"factors_{split}.parquet",
                    groups, idf, config["features"]["batch_rows"])
    spec = {
        "baseline": baseline, "groups": groups, "nullable": NULLABLE_FIELD_COLUMNS,
        "requires_full_candidate_group": ["candidate_context"],
    }
    write_json(spec, models / "factor_pool_columns.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--mode", choices=["development", "formal"], default="development")
    args = parser.parse_args()
    execute(args.config, args.mode)


if __name__ == "__main__":
    main()
