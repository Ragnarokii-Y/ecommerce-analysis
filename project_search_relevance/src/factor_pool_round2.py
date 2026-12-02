"""Expand the 56-column baseline with product-role, catalog, and peer evidence."""

import argparse
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.sparse import vstack

from .features import (
    bm25_weights, locations, normalize, query_fields, read_configuration, temporary_path,
    tokenize, write_json,
)


PEER_COLUMNS = [
    "peer_title_nearest_similarity",
    "peer_title_top3_mean_similarity",
    "peer_title_close_fraction",
    "peer_bm25_anchor_mean_similarity",
    "peer_semantic_anchor_mean_similarity",
    "peer_nearest_weighted_query_coverage",
]
IDENTITY = ["example_id", "query_id"]
PAIR_COLUMNS = [*IDENTITY, "query_clean", "title_clean"]
SIGNALS = ["bm25_score", "semantic_q_title", "query_coverage"]
TOP_PEERS = 3
CLOSE_SIMILARITY = 0.65


def anchor_sets(signal):
    """Return positive-signal references with every tie at the cutoff retained."""
    positive = np.flatnonzero(signal > 0)
    order = positive[np.argsort(-signal[positive], kind="stable")]
    anchors = []
    for row in range(len(signal)):
        remaining = order[order != row]
        if len(remaining) > TOP_PEERS:
            cutoff = signal[remaining[TOP_PEERS - 1]]
            remaining = remaining[signal[remaining] >= cutoff]
        anchors.append(remaining)
    return anchors


def peer_values(similarity, bm25, semantic, coverage):
    """Cross-candidate evidence for one complete query group, excluding self."""
    count = len(similarity)
    values = np.zeros((count, len(PEER_COLUMNS)), dtype=np.float32)
    if count < 2:
        return values
    np.fill_diagonal(similarity, -1.0)
    lexical_anchors = anchor_sets(bm25)
    semantic_anchors = anchor_sets(semantic)
    for row, scores in enumerate(similarity):
        strongest = np.sort(scores[scores >= 0])[-TOP_PEERS:]
        cutoff = strongest[0]
        # Excluding zero-weight ties avoids assigning evidence to unrelated titles.
        neighbors = (scores >= cutoff) & (scores > 0)
        weights = scores[neighbors]
        values[row, :3] = (
            strongest[-1], strongest.mean(),
            np.count_nonzero(scores >= CLOSE_SIMILARITY) / (count - 1),
        )
        for index, anchors in enumerate((lexical_anchors[row], semantic_anchors[row]), start=3):
            if len(anchors):
                values[row, index] = scores[anchors].mean()
        if len(weights):
            values[row, 5] = np.dot(weights, coverage[neighbors]) / weights.sum()
    return values


def build_peers(identity, titles, baseline, vectorizer, batch_rows):
    matrices = [
        vectorizer.transform(titles[start:start + batch_rows])
        for start in range(0, len(titles), batch_rows)
    ]
    documents = vstack(matrices, format="csr")
    del matrices
    output = np.empty((len(titles), len(PEER_COLUMNS)), dtype=np.float32)
    groups = identity.groupby("query_id", sort=False).indices
    bm25, semantic, coverage = (baseline[name].to_numpy() for name in SIGNALS)
    for indices in groups.values():
        group_documents = documents[indices]
        similarities = np.clip((group_documents @ group_documents.T).toarray(), 0.0, 1.0)
        output[indices] = peer_values(
            similarities, bm25[indices], semantic[indices], coverage[indices]
        )
    return output


def build_split(pairs_file, baseline_file, output, columns, vectorizer, catalog, idf, batch_rows):
    from .factor_roles import role_values

    source = pq.ParquetFile(pairs_file)
    pairs = source.read(columns=PAIR_COLUMNS)
    identity = pairs.select(IDENTITY).to_pandas()
    baseline = pd.read_parquet(baseline_file, columns=["example_id", *SIGNALS])
    if (not identity["example_id"].is_unique
            or not np.array_equal(identity["example_id"].to_numpy(),
                                  baseline["example_id"].to_numpy())):
        raise ValueError(f"Baseline does not align with {pairs_file}.")
    queries = pairs["query_clean"].to_pylist()
    titles = [normalize(text) for text in pairs["title_clean"].to_pylist()]
    del pairs
    peers = build_peers(identity, titles, baseline, vectorizer, batch_rows)
    ids = identity["example_id"].to_numpy()
    schema = pa.schema([("example_id", pa.int64())] + [(name, pa.float32()) for name in columns])
    pending = temporary_path(output)
    try:
        with pq.ParquetWriter(pending, schema, compression="zstd") as writer:
            for start in range(0, len(ids), batch_rows):
                stop = min(start + batch_rows, len(ids))
                rows = []
                for query, title in zip(queries[start:stop], titles[start:stop], strict=True):
                    query = normalize(query)
                    query_tokens = query_fields(query)[0]
                    title_tokens = tuple(tokenize(title))
                    rows.append((
                        *role_values(query, title, query_tokens, title_tokens, idf),
                        *catalog.values(query_tokens, title_tokens),
                    ))
                array = np.column_stack((np.asarray(rows, dtype=np.float32), peers[start:stop]))
                if array.shape[1] != len(columns) or not np.isfinite(array).all():
                    raise ValueError(f"Unexpected factor widths or values in {output}.")
                arrays = [pa.array(ids[start:stop], type=pa.int64())]
                arrays.extend(pa.array(column, type=pa.float32()) for column in array.T)
                writer.write_table(pa.Table.from_arrays(arrays, schema=schema))
        if pq.ParquetFile(pending).metadata.num_rows != len(ids):
            raise ValueError(f"Unexpected factor row count in {output}.")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    print(f"{output.name}: {len(ids):,} pairs and {len(columns)} new factors.", flush=True)


def execute(config_path, mode):
    from .factor_catalog import CATALOG_COLUMNS, fit_catalog
    from .factor_roles import ROLE_COLUMNS

    project, config = read_configuration(config_path)
    training, _, models = locations(project, config, mode, "train")
    data_dir = project / "data/processed/factor_pool_round2"
    if mode == "development":
        data_dir /= "development"
    previous = json.loads((models / "factor_pool_columns.json").read_text(encoding="utf-8"))
    previous_pair = [name for group, factors in previous["groups"].items()
                     if group != "candidate_context" for name in factors]
    baseline = previous["baseline"] + previous_pair
    if len(baseline) != 56 or len(set(baseline)) != 56:
        raise ValueError("Round two requires the original 56 pair features.")
    groups = {
        "product_roles": ROLE_COLUMNS,
        "catalog_affinity": CATALOG_COLUMNS,
        "peer_consensus": PEER_COLUMNS,
    }
    columns = list(itertools.chain.from_iterable(groups.values()))
    if len(set(baseline + columns)) != len(baseline) + len(columns):
        raise ValueError("Round two factor groups contain duplicate names.")
    idf = bm25_weights(json.loads((models / "bm25_statistics.json").read_text(encoding="utf-8")))
    vectorizer = joblib.load(models / "tfidf_vectorizer.joblib")
    catalog = fit_catalog(training, models / "factor_catalog_round2.npz")
    for split in ("train", "validation"):
        pairs, base, _ = locations(project, config, mode, split)
        build_split(pairs, base, data_dir / f"factors_{split}.parquet", columns,
                    vectorizer, catalog, idf, config["features"]["batch_rows"])
    write_json({
        "baseline": baseline, "groups": groups, "nullable": [],
        "requires_full_candidate_group": ["peer_consensus"],
    }, models / "factor_pool_round2_columns.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--mode", choices=["development", "formal"], default="development")
    args = parser.parse_args()
    execute(args.config, args.mode)


if __name__ == "__main__":
    main()
