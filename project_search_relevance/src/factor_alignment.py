"""Additional lexical alignment features for a query and a product title."""

from functools import lru_cache


ALIGNMENT_COLUMNS = [
    "title_idf_query_coverage",
    "title_token_precision",
    "title_query_bigram_coverage",
    "title_query_ordered_pair_coverage",
    "title_query_phrase_hit",
    "title_prefix5_query_coverage",
    "title_query_char3_coverage",
    "title_query_exact",
]


@lru_cache(maxsize=30000)
def token_trigrams(token):
    bounded = f"^{token}$"
    return frozenset(bounded[index : index + 3] for index in range(len(token)))


@lru_cache(maxsize=20000)
def query_terms(query_tokens):
    words = frozenset(query_tokens)
    adjacent_pairs = frozenset(zip(query_tokens, query_tokens[1:]))
    trigrams = frozenset().union(*(token_trigrams(word) for word in words))
    return words, adjacent_pairs, trigrams


def weighted_coverage(query_words, matched_words, idf):
    # A word unseen in the training titles is at least as specific as any
    # known word in the query. With no known words, give them equal weight.
    unknown_weight = max((idf[word] for word in query_words if word in idf), default=1.0)
    total_weight = sum(idf.get(word, unknown_weight) for word in sorted(query_words))
    matched_weight = sum(idf.get(word, unknown_weight) for word in sorted(matched_words))
    return matched_weight / total_weight


def title_order(query_tokens, adjacent_pairs, title_tokens):
    if not adjacent_pairs:
        return 0.0, 0.0, False

    first = {}
    last = {}
    for index, token in enumerate(title_tokens):
        first.setdefault(token, index)
        last[token] = index

    contiguous_pairs = adjacent_pairs.intersection(zip(title_tokens, title_tokens[1:]))
    ordered_pairs = sum(
        left in first and right in last and first[left] < last[right]
        for left, right in adjacent_pairs
    )
    query_length = len(query_tokens)
    phrase_hit = len(contiguous_pairs) == len(adjacent_pairs) and any(
        title_tokens[start : start + query_length] == query_tokens
        for start in range(len(title_tokens) - query_length + 1)
    )
    return (
        len(contiguous_pairs) / len(adjacent_pairs),
        ordered_pairs / len(adjacent_pairs),
        phrase_hit,
    )


def alignment_values(query, title, query_tokens, title_tokens, idf):
    """Return one row of factors in the order given by ALIGNMENT_COLUMNS."""
    if not query_tokens or not title_tokens:
        return (0.0,) * len(ALIGNMENT_COLUMNS)

    query_words, adjacent_pairs, query_trigrams = query_terms(query_tokens)
    title_words = set(title_tokens)
    matched_words = query_words & title_words
    bigrams, ordered_pairs, phrase_hit = title_order(query_tokens, adjacent_pairs, title_tokens)
    title_trigrams = set().union(*(token_trigrams(word) for word in title_words))
    return (
        weighted_coverage(query_words, matched_words, idf),
        len(matched_words) / len(title_words),
        bigrams,
        ordered_pairs,
        phrase_hit,
        len(query_words.intersection(title_tokens[:5])) / len(query_words),
        len(query_trigrams.intersection(title_trigrams)) / len(query_trigrams),
        query_tokens == title_tokens,
    )
