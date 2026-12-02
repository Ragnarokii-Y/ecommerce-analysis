"""Unsupervised cross-token affinity fitted on the catalog's training titles."""

from array import array
from collections import Counter
from math import floor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix

from .features import fraction, normalize, temporary_path, tokenize


CATALOG_COLUMNS = [
    "catalog_query_vocab_coverage",
    "catalog_unmatched_query_supported_rate",
    "catalog_unmatched_query_best_mean",
    "catalog_unmatched_query_best_max",
    "catalog_unmatched_title_best_mean",
    "catalog_query_soft_coverage",
    "catalog_mutual_unmatched_query_rate",
]
ASSET_VERSION = 1
SHRINKAGE = 20


class CatalogAffinity:
    """A compact, reusable directed lookup for co-occurrence neighbors."""

    def __init__(self, vocabulary, neighbor_ids, neighbor_scores, strong_score):
        self.term_ids = {str(term): index for index, term in enumerate(vocabulary)}
        self.neighbors = [
            {int(index): float(score) for index, score in zip(ids, scores, strict=True)
             if index >= 0}
            for ids, scores in zip(neighbor_ids, neighbor_scores, strict=True)
        ]
        self.strong_score = strong_score

    def values(self, query_tokens, title_tokens):
        query = set(query_tokens)
        title = set(title_tokens)
        missing_query = query - title
        extra_title = title - query
        lookup = self.term_ids
        query_ids = {lookup[term] for term in missing_query if term in lookup}
        title_ids = {lookup[term] for term in extra_title if term in lookup}
        vocabulary_coverage = fraction(sum(term in lookup for term in query), len(query))
        exact_hits = len(query) - len(missing_query)
        if not query_ids or not title_ids:
            return vocabulary_coverage, 0.0, 0.0, 0.0, 0.0, fraction(exact_hits, len(query)), 0.0

        neighbors = self.neighbors
        strong_score = self.strong_score
        query_sum = query_max = 0.0
        supported = mutual = 0
        for query_id in sorted(query_ids):
            best = 0.0
            reciprocal = False
            for title_id in title_ids:
                score = neighbors[query_id].get(title_id, 0.0)
                best = max(best, score)
                if score >= strong_score and neighbors[title_id].get(query_id, 0.0) >= strong_score:
                    reciprocal = True
            query_sum += best
            query_max = max(query_max, best)
            supported += best >= strong_score
            mutual += reciprocal

        title_sum = sum(max(neighbors[title_id].get(query_id, 0.0) for query_id in query_ids)
                        for title_id in sorted(title_ids))
        return (
            vocabulary_coverage,
            fraction(supported, len(missing_query)),
            fraction(query_sum, len(missing_query)),
            query_max,
            fraction(title_sum, len(extra_title)),
            fraction(exact_hits + query_sum, len(query)),
            fraction(mutual, len(missing_query)),
        )


def normalized_training_titles(training_path):
    titles = {}
    source = pq.ParquetFile(training_path)
    columns = ["title_clean"]
    if "split" in source.schema_arrow.names:
        columns.append("split")
    for batch in source.iter_batches(columns=columns, batch_size=12000):
        if batch.num_columns == 2 and set(batch.column(1).to_pylist()) != {"train"}:
            raise ValueError("Catalog affinity can only be fitted on the training split.")
        for value in batch.column(0).to_pylist():
            if value:
                title = normalize(value)
                if title:
                    titles[title] = None
    if not titles:
        raise ValueError("Catalog training requires at least one nonempty title.")
    return titles


def document_incidence(titles, terms):
    ids = {term: i for i, term in enumerate(terms)}
    indices = array("i")
    offsets = np.empty(len(titles) + 1, dtype=np.int32)
    offsets[0] = 0
    for row, title in enumerate(titles, start=1):
        indices.extend(sorted({ids[token] for token in tokenize(title) if token in ids}))
        offsets[row] = len(indices)
    columns = np.frombuffer(indices, dtype=np.intc)
    return csr_matrix((np.ones(len(columns), dtype=np.int32), columns, offsets),
                      shape=(len(titles), len(terms)))


def select_neighbors(incidence, frequencies, min_pair_count, top_neighbors):
    n_docs, n_terms = incidence.shape
    neighbor_ids = np.full((n_terms, top_neighbors), -1, dtype=np.int32)
    neighbor_scores = np.zeros((n_terms, top_neighbors), dtype=np.float32)
    if not n_terms:
        return neighbor_ids, neighbor_scores

    pair_counts = (incidence.T.tocsr() @ incidence).tocsr()
    document_count = float(n_docs)
    for origin in range(n_terms):
        start, end = pair_counts.indptr[origin:origin + 2]
        indices = pair_counts.indices[start:end]
        counts = pair_counts.data[start:end]
        keep = (indices != origin) & (counts >= min_pair_count) & (counts < n_docs)
        destinations = indices[keep]
        joint = counts[keep].astype(np.float64)
        if not len(destinations):
            continue
        association = np.log(joint * document_count / (frequencies[origin] * frequencies[destinations]))
        positive = association > 0
        destinations = destinations[positive]
        joint = joint[positive]
        association = association[positive]
        npmi = association / -np.log(joint / document_count)
        strength = np.clip(npmi * joint / (joint + SHRINKAGE), 0.0, 1.0)
        chosen = np.lexsort((destinations, -strength))[:top_neighbors]
        neighbor_ids[origin, :len(chosen)] = destinations[chosen]
        neighbor_scores[origin, :len(chosen)] = strength[chosen]
    return neighbor_ids, neighbor_scores


def fit_catalog(training_path, output_path, *, vocab_limit=4000, min_df=30, max_df=0.20,
                min_pair_count=12, top_neighbors=24, strong_score=0.12):
    """Fit on title text only and write a portable, non-pickle NPZ asset."""
    if min(vocab_limit, min_df, min_pair_count, top_neighbors) < 1:
        raise ValueError("Vocabulary, frequency, pair count, and neighbor limits must be positive.")
    if not 0 < max_df < 1 or not 0 < strong_score <= 1:
        raise ValueError("Catalog max_df must be in (0, 1) and strong_score in (0, 1].")
    titles = normalized_training_titles(training_path)
    counts = Counter()
    for title in titles:
        counts.update(set(tokenize(title)))
    maximum_title_count = floor(len(titles) * max_df)
    vocabulary = sorted((term for term, count in counts.items()
                         if min_df <= count <= maximum_title_count),
                        key=lambda term: (-counts[term], term))[:vocab_limit]
    frequencies = np.asarray([counts[term] for term in vocabulary], dtype=np.float64)
    incidence = document_incidence(titles, vocabulary)
    neighbor_ids, neighbor_scores = select_neighbors(incidence, frequencies,
                                                    min_pair_count, top_neighbors)
    output_path = Path(output_path)
    pending = temporary_path(output_path)
    try:
        with pending.open("wb") as destination:
            np.savez_compressed(destination, version=ASSET_VERSION, vocabulary=np.asarray(
                vocabulary, dtype=np.str_), neighbor_ids=neighbor_ids, neighbor_scores=neighbor_scores,
                title_count=len(titles), title_document_frequencies=frequencies.astype(np.int32),
                vocab_limit=vocab_limit, min_df=min_df, max_df=max_df,
                min_pair_count=min_pair_count, top_neighbors=top_neighbors,
                shrinkage=SHRINKAGE, strong_score=strong_score)
        pending.replace(output_path)
    finally:
        pending.unlink(missing_ok=True)
    print(f"{output_path.name}: {len(titles):,} distinct training titles, "
          f"{len(vocabulary):,} terms, {np.count_nonzero(neighbor_scores):,} directed edges.", flush=True)
    return CatalogAffinity(vocabulary, neighbor_ids, neighbor_scores, strong_score)


def load_catalog(output_path):
    with np.load(output_path, allow_pickle=False) as asset:
        if asset["version"].item() != ASSET_VERSION:
            raise ValueError("Unknown catalog-affinity asset version.")
        vocabulary = asset["vocabulary"]
        neighbors = asset["neighbor_ids"]
        scores = asset["neighbor_scores"]
        threshold = asset["strong_score"].item()
        if (vocabulary.ndim != 1 or neighbors.ndim != 2 or
                neighbors.shape != scores.shape or neighbors.shape[0] != len(vocabulary)):
            raise ValueError("Catalog-affinity asset has inconsistent dimensions.")
        if (np.any(neighbors < -1) or np.any(neighbors >= len(vocabulary)) or
                not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)) or
                not 0 < threshold <= 1):
            raise ValueError("Catalog-affinity asset has invalid neighbor scores.")
        return CatalogAffinity(vocabulary, neighbors, scores, threshold)
