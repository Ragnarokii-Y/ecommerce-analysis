"""Build reusable, row-aligned features for exact-match classification."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import mkstemp
import os
import unicodedata

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
import yaml


LEXICAL = [
    "tfidf_cosine", "bm25_score", "query_coverage", "token_jaccard", "title_len",
]
QUERY_CONSTRAINTS = [
    "query_len", "is_single_query", "has_negation", "negated_term_hit_title",
    "negated_phrase_hit_title", "bm25_x_negation", "query_has_number",
    "query_number_coverage", "query_has_model_token", "query_model_coverage",
    "query_has_unit_spec", "query_unit_spec_coverage", "query_mentions_brand",
    "brand_missing", "query_mentions_color", "color_missing",
]
SEMANTIC_EVIDENCE = [
    "title_repeat_ratio", "description_missing", "bullet_missing", "body_missing",
    "unsupported_title_ratio", "semantic_q_title", "semantic_q_body",
]
GROUPS = {
    "lexical": LEXICAL,
    "query_constraints": QUERY_CONSTRAINTS,
    "semantic_evidence": SEMANTIC_EVIDENCE,
}
FULL = LEXICAL + QUERY_CONSTRAINTS + SEMANTIC_EVIDENCE
TEXT_RULE_VERSION = 1
TOKEN = re.compile(r"[^\W_]+(?:[.'-][^\W_]+)*", re.UNICODE)
SPACE = re.compile(r"\s+")
NEGATION = frozenset({
    "no", "not", "never", "without", "non", "don't", "doesn't", "isn't",
    "aren't", "won't", "can't", "cannot",
})
NEGATION_BOUNDARY = frozenset({"and", "or", "but", "for", "with", "a", "an", "the"})
UNITS = {
    "inch": "in", "inches": "in", "in": "in", "mm": "mm", "cm": "cm",
    "gb": "gb", "tb": "tb", "mb": "mb", "w": "w", "watt": "w",
    "watts": "w", "v": "v", "volt": "v", "volts": "v", "oz": "oz",
    "lb": "lb", "lbs": "lb", "mah": "mah", "hz": "hz", "khz": "khz",
}
UNIT_PART = "|".join(sorted(UNITS, key=len, reverse=True))
UNIT_SPEC = re.compile(
    r'(?<![\w.])([0-9]+(?:\.[0-9]+)?)\s*(' + UNIT_PART + r'|")(?!\w)'
)
NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
HAS_LETTER = re.compile(r"[^\W\d_]", re.UNICODE)
DASH_AND_QUOTE = str.maketrans({
    "‘": "'", "’": "'", "–": "-", "—": "-", "−": "-", "″": '"', "“": '"', "”": '"',
})
RATIO_COLUMNS = {
    "tfidf_cosine", "query_coverage", "token_jaccard", "title_repeat_ratio",
    "query_number_coverage", "query_model_coverage", "query_unit_spec_coverage",
    "unsupported_title_ratio",
}


def normalize(text):
    return SPACE.sub(" ", unicodedata.normalize("NFKC", text).translate(DASH_AND_QUOTE)
                     .casefold()).strip()


def tokenize(text):
    return TOKEN.findall(text)


def text_fields(text):
    return tuple(tokenize(normalize(text)))


def fraction(numerator, denominator):
    return numerator / denominator if denominator else 0.0


def contains_phrase(tokens, phrase):
    length = len(phrase)
    return bool(length) and any(tokens[i:i + length] == phrase
                                for i in range(len(tokens) - length + 1))


def constraints(text, tokens):
    model = {t for t in tokens if HAS_LETTER.search(t) and NUMBER.search(t)
             and UNIT_SPEC.fullmatch(t) is None}
    specs = {(float(value), UNITS.get(unit, "in")) for value, unit in UNIT_SPEC.findall(text)}
    return set(NUMBER.findall(text)), model, specs


def negated_phrases(tokens):
    phrases = []
    for index, word in enumerate(tokens):
        if word.startswith("non-") and len(word) > 4:
            phrases.append((word[4:],))
        if word in NEGATION:
            phrase = []
            for following in tokens[index + 1:index + 4]:
                if following in NEGATION or following in NEGATION_BOUNDARY:
                    break
                phrase.append(following)
            if phrase:
                phrases.append(tuple(phrase))
    return phrases


@lru_cache(maxsize=40000)
def query_fields(text):
    normalized = normalize(text)
    tokens = tuple(tokenize(normalized))
    phrases = negated_phrases(tokens)
    negation = any(t in NEGATION or t.startswith("non-") for t in tokens)
    return tokens, set(tokens), constraints(normalized, tokens), phrases, negation


def read_configuration(path):
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as file:
        return path.parent, yaml.safe_load(file)


def locations(project, config, mode, split):
    formal = mode == "formal"
    model_dir = project / "results/models"
    feature_dir = project / "data/processed"
    if not formal:
        model_dir /= "development"
        feature_dir /= "development"
    data_key = f"pairs_{split}" if formal else f"sample_{split}"
    return project / config["data"][data_key], feature_dir / f"features_{split}.parquet", model_dir


def temporary_path(destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, path = mkstemp(prefix=f".{destination.name}.", suffix=".tmp",
                           dir=destination.parent)
    os.close(handle)
    return Path(path)


def write_json(value, destination):
    pending = temporary_path(destination)
    try:
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(destination)
    finally:
        pending.unlink(missing_ok=True)


def fit_statistics(training, settings):
    column = pq.read_table(training, columns=["title_clean"])["title_clean"]
    documents = list(dict.fromkeys(normalize(title) for title in column.to_pylist()))
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize, token_pattern=None, lowercase=False, ngram_range=(1, 2),
        norm="l2", use_idf=True, smooth_idf=True, sublinear_tf=False,
        min_df=settings["tfidf"]["min_df"], max_features=settings["tfidf"]["max_features"],
        dtype=np.float32,
    )
    vectorizer.fit(documents)

    document_frequency = Counter()
    total_tokens = 0
    for document in documents:
        tokens = tokenize(document)
        total_tokens += len(tokens)
        document_frequency.update(set(tokens))
    n_documents = len(documents)
    if not total_tokens:
        raise ValueError("Training titles contain no tokens.")
    statistics = {
        "text_rule_version": TEXT_RULE_VERSION,
        "document_count": n_documents,
        "average_document_length": total_tokens / n_documents,
        "document_frequency": dict(sorted(document_frequency.items())),
        "idf_formula": "log(1 + (N - df + 0.5) / (df + 0.5))",
        "unseen_query_term": "skip",
        "query_term_frequency": "once per distinct query token",
        **settings["bm25"],
    }
    print(f"Training corpus: {n_documents:,} unique titles; "
          f"{len(vectorizer.vocabulary_):,} TF-IDF features.", flush=True)
    return vectorizer, statistics


def bm25_weights(statistics):
    count = statistics["document_count"]
    return {term: math.log1p((count - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in statistics["document_frequency"].items()}


def bm25_score(query_words, title_tokens, weights, statistics):
    counts = Counter(title_tokens)
    k1 = statistics["k1"]
    b = statistics["b"]
    length_penalty = k1 * (1.0 - b + b * len(title_tokens)
                           / statistics["average_document_length"])
    return sum(weights[word] * counts[word] * (k1 + 1.0) / (counts[word] + length_penalty)
               for word in sorted(query_words & counts.keys() & weights.keys()))


def semantic_scores(source, cache_dir, project, settings, batch_rows):
    from .semantic_features import encode_texts, semantic_metadata

    inputs = pq.read_table(source, columns=[
        "query_clean", "title_clean", "product_bullet_point", "product_description",
        "bullet_missing", "description_missing",
    ])
    values = inputs.to_pydict()
    del inputs
    # Clean individual source fields using A's same HTML entity/whitespace rules.
    from .build_data import clean_text
    bodies = [
        clean_text(bullet if not no_bullet else description)
        if not (no_bullet and no_description) else ""
        for bullet, description, no_bullet, no_description in zip(
            values["product_bullet_point"], values["product_description"],
            values["bullet_missing"], values["description_missing"], strict=True,
        )
    ]
    queries, titles = values["query_clean"], values["title_clean"]
    del values
    text_index = dict.fromkeys(queries)
    text_index.update(dict.fromkeys(titles))
    text_index.update(dict.fromkeys(bodies))
    texts = list(text_index)
    for index, value in enumerate(texts):
        text_index[value] = index
    indices = [np.fromiter((text_index[value] for value in column), dtype=np.intp)
               for column in (queries, titles, bodies)]
    missing = np.fromiter((not body for body in bodies), dtype=np.bool_)
    del text_index, queries, titles, bodies

    model = semantic_metadata(project, settings)
    keys = [hashlib.sha256(value.encode("utf-8")).digest() for value in texts]
    fingerprint = hashlib.sha256()
    for key in keys:
        fingerprint.update(key)
    signature = {"encoder": model, "rows": len(texts), "key_digest": fingerprint.hexdigest()}
    cache_file = cache_dir / "embeddings.npy"
    cache_metadata = cache_dir / "metadata.json"
    if (cache_metadata.exists() and cache_file.exists()
            and (cache_dir / "keys.parquet").exists()
            and json.loads(cache_metadata.read_text(encoding="utf-8")) == signature):
        vectors = np.load(cache_file, mmap_mode="r", allow_pickle=False)
    else:
        print(f"{source.name}: encoding {len(texts):,} distinct texts on CPU.", flush=True)
        pending = temporary_path(cache_file)
        try:
            with pending.open("wb") as output:
                np.save(output, encode_texts(texts, project, settings), allow_pickle=False)
            cache_metadata.unlink(missing_ok=True)
            pending.replace(cache_file)
        finally:
            pending.unlink(missing_ok=True)
        vectors = np.load(cache_file, mmap_mode="r", allow_pickle=False)
        keys_file = cache_dir / "keys.parquet"
        pending = temporary_path(keys_file)
        try:
            pq.write_table(pa.table({"text_sha256": pa.array(keys, type=pa.binary(32))}), pending)
            pending.replace(keys_file)
        finally:
            pending.unlink(missing_ok=True)
        write_json(signature, cache_metadata)
    if vectors.ndim != 2 or vectors.shape[0] != len(texts):
        raise ValueError(f"Embedding cache has an invalid shape: {cache_file}")
    del texts, keys
    query_ids, title_ids, body_ids = indices
    result = [np.empty(len(query_ids), dtype=np.float32) for _ in range(2)]
    for start in range(0, len(query_ids), batch_rows):
        region = slice(start, start + batch_rows)
        query_vectors = vectors[query_ids[region]]
        for output, candidate_ids in zip(result, (title_ids, body_ids), strict=True):
            output[region] = np.clip(np.einsum("ij,ij->i", query_vectors,
                                               vectors[candidate_ids[region]]), -1, 1)
    result[1][missing] = np.nan
    return result


def make_feature_batch(batch, vectorizer, statistics, weights, semantic):
    values = batch.to_pydict()
    queries = [normalize(query) for query in values["query_clean"]]
    titles = [normalize(title) for title in values["title_clean"]]
    query_vectors = vectorizer.transform(queries)
    title_vectors = vectorizer.transform(titles)
    cosine = np.clip(np.asarray(query_vectors.multiply(title_vectors).sum(axis=1)).ravel(), 0, 1)
    records = []
    for i, title in enumerate(titles):
        q_tokens, q_words, (q_numbers, q_models, q_units), phrases, negation = query_fields(queries[i])
        title_tokens = tuple(tokenize(title))
        title_words = set(title_tokens)
        intersection = q_words & title_words
        raw_bm25 = bm25_score(q_words, title_tokens, weights, statistics)
        title_numbers, title_models, title_units = constraints(title, title_tokens)
        negated_terms = {token for phrase in phrases for token in phrase}
        explicit_negations = negated_phrases(title_tokens)
        brand = text_fields(values["product_brand"][i])
        color = text_fields(values["product_color"][i])
        record = [
            cosine[i], raw_bm25, fraction(len(intersection), len(q_words)),
            fraction(len(intersection), len(q_words | title_words)), len(title_tokens),
            len(q_tokens), len(q_tokens) == 1, negation, bool(negated_terms & title_words),
            any(contains_phrase(title_phrase, phrase)
                for title_phrase in explicit_negations for phrase in phrases),
            raw_bm25 * negation, bool(q_numbers), fraction(len(q_numbers & title_numbers), len(q_numbers)),
            bool(q_models), fraction(len(q_models & title_models), len(q_models)),
            bool(q_units), fraction(len(q_units & title_units), len(q_units)),
            contains_phrase(q_tokens, brand), values["brand_missing"][i],
            contains_phrase(q_tokens, color), values["color_missing"][i],
        ]
        if semantic is not None:
            body_missing = values["body_missing"][i]
            unsupported = None
            if not body_missing:
                body_words = set(text_fields(values["body_clean"][i]))
                unsupported = fraction(len(title_words - q_words - body_words), len(title_words))
            record.extend([
                fraction(len(title_tokens) - len(title_words), len(title_tokens)),
                values["description_missing"][i], values["bullet_missing"][i], body_missing,
                unsupported, semantic[0][i], None if body_missing else semantic[1][i],
            ])
        records.append(record)

    columns = FULL if semantic is not None else LEXICAL + QUERY_CONSTRAINTS
    result = {"example_id": pa.array(values["example_id"], type=pa.int64())}
    for name, sequence in zip(columns, zip(*records, strict=True), strict=True):
        array = np.array(sequence, dtype=np.float32)
        absent = np.isnan(array)
        permitted = (name in {"unsupported_title_ratio", "semantic_q_body"}
                     and semantic is not None
                     and np.array_equal(absent, np.asarray(values["body_missing"])))
        if np.isinf(array).any() or (absent.any() and not permitted):
            raise ValueError(f"Unexpected non-finite values in {name}.")
        if name in RATIO_COLUMNS and ((array < 0) | (array > 1)).any():
            raise ValueError(f"Invalid ratio in {name}.")
        if name.startswith("semantic_q_") and ((array < -1) | (array > 1)).any():
            raise ValueError(f"Invalid semantic similarity in {name}.")
        result[name] = pa.array(array, mask=absent, type=pa.float32())
    return pa.table(result)


def build_split(source, output, project, settings, vectorizer, statistics, full):
    input_file = pq.ParquetFile(source)
    columns = [
        "example_id", "query_clean", "title_clean", "product_brand", "product_color",
        "brand_missing", "color_missing",
    ]
    batch_rows = settings["batch_rows"]
    semantic = None
    if full:
        columns += ["body_clean", "body_missing", "description_missing", "bullet_missing"]
        semantic = semantic_scores(source, output.parent / "embedding_cache" / source.stem,
                                   project, settings["semantic"], batch_rows)
    weights = bm25_weights(statistics)
    pending = temporary_path(output)
    writer = None
    offset = 0
    previous = None
    try:
        try:
            for batch in input_file.iter_batches(batch_size=batch_rows, columns=columns):
                ids = batch["example_id"].to_numpy()
                if (previous is not None and ids[0] <= previous) or np.any(ids[1:] <= ids[:-1]):
                    raise ValueError(f"Source IDs must be sorted and unique in {source}")
                previous = ids[-1]
                region = slice(offset, offset + batch.num_rows)
                scores = [column[region] for column in semantic] if full else None
                table = make_feature_batch(batch, vectorizer, statistics, weights, scores)
                if writer is None:
                    writer = pq.ParquetWriter(pending, table.schema, compression="zstd")
                writer.write_table(table)
                offset += table.num_rows
        finally:
            if writer is not None:
                writer.close()
        if not offset or offset != input_file.metadata.num_rows:
            raise ValueError(f"Unexpected feature row count for {source}: {offset}")
        pending.replace(output)
    finally:
        pending.unlink(missing_ok=True)
    try:
        label = output.relative_to(project)
    except ValueError:
        label = output
    print(f"{label}: {offset:,} rows.", flush=True)


def execute(config_path, mode, stage):
    # Store the callable under its importable package name when launched with -m.
    from .features import tokenize as stable_tokenize

    project, config = read_configuration(config_path)
    settings = config["features"]
    training, _, models = locations(project, config, mode, "train")
    vectorizer_file = models / "tfidf_vectorizer.joblib"
    bm25_file = models / "bm25_statistics.json"
    columns_file = models / "feature_columns.json"
    if stage == "lexical":
        vectorizer, statistics = fit_statistics(training, settings)
        vectorizer.tokenizer = stable_tokenize
        pending = temporary_path(vectorizer_file)
        try:
            joblib.dump(vectorizer, pending, compress=3)
            pending.replace(vectorizer_file)
        finally:
            pending.unlink(missing_ok=True)
        write_json(statistics, bm25_file)
    else:
        vectorizer = joblib.load(vectorizer_file)
        statistics = json.loads(bm25_file.read_text(encoding="utf-8"))
        if statistics["text_rule_version"] != TEXT_RULE_VERSION:
            raise ValueError("Saved lexical statistics use another tokenization version.")
        from .semantic_features import semantic_metadata

        frozen = {
            "simple": ["tfidf_cosine"], "full": FULL, "groups": GROUPS,
            "text_rule_version": TEXT_RULE_VERSION,
            "vectorizer_sha256": hashlib.sha256(vectorizer_file.read_bytes()).hexdigest(),
            "bm25_sha256": hashlib.sha256(bm25_file.read_bytes()).hexdigest(),
            "semantic": semantic_metadata(project, settings["semantic"]),
        }
    if stage == "test":
        if mode != "formal" or json.loads(columns_file.read_text(encoding="utf-8")) != frozen:
            raise ValueError("Build formal train and validation full features before test.")
        splits = ("test",)
    else:
        columns_file.unlink(missing_ok=True)
        splits = ("train", "validation")
    for split in splits:
        source, output, _ = locations(project, config, mode, split)
        build_split(source, output, project, settings, vectorizer, statistics, stage != "lexical")
    if stage == "full":
        write_json(frozen, columns_file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--mode", choices=["development", "formal"], default="development")
    parser.add_argument("--stage", choices=["lexical", "full", "test"], default="lexical")
    args = parser.parse_args()
    if args.stage == "test" and args.mode != "formal":
        parser.error("The test stage requires --mode formal.")
    execute(args.config, args.mode, args.stage)


if __name__ == "__main__":
    main()
