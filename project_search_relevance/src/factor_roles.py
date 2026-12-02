"""Approximate main-product and compatibility-reference roles in text."""

from functools import lru_cache

from .factor_alignment import weighted_coverage


ROLE_COLUMNS = [
    "title_has_role_clause",
    "query_has_role_clause",
    "query_main_in_title_main_idf",
    "query_main_in_title_reference_idf",
    "query_main_in_title_reference_only_idf",
    "query_reference_in_title_reference_idf",
    "query_reference_in_title_main_only_idf",
    "title_main_query_content_precision",
    "both_query_roles_fully_aligned",
]

EXPLICIT_MARKERS = {
    "compatible": (("compatible", "with"), ("compatible", "for")),
    "designed": (("designed", "for"), ("designed", "to", "fit")),
    "intended": (("intended", "for"),),
    "made": (("made", "for"),),
    "replacement": (("replacement", "for"),),
    "works": (("works", "with"),),
    "suitable": (("suitable", "for"),),
    "to": (("to", "fit"),),
    "fits": (("fits",),),
    "replaces": (("replaces",),),
}
ROLE_HEAD_WORDS = frozenset({
    "accessory", "adapter", "adaptor", "battery", "belt", "blade", "bracket", "brush", "cable",
    "cartridge", "case", "charger", "connector", "container", "cover", "cup", "dock",
    "filter", "fitting", "gasket", "guard", "holder", "kit", "knob", "lens", "liner",
    "mat", "mount", "nozzle", "pad", "plug", "protector", "refill", "remote", "seal",
    "sleeve", "stand", "strap", "string", "tank", "tray", "tube", "wheel",
})
FUNCTION_WORDS = frozenset({
    "a", "an", "and", "as", "by", "for", "from", "in", "of", "on", "or", "the", "to",
    "used", "with", "without",
})
PLAIN_FOR_EXCLUSIONS = frozenset({
    "adults", "boys", "children", "girls", "hours", "kids", "men", "minutes", "months",
    "replacement", "sale", "seconds", "use", "women", "years",
})
NEGATED_MARKERS = frozenset({"no", "not", "never", "without"})


def content_words(tokens):
    return frozenset(tokens) - FUNCTION_WORDS


def guarded_for(tokens, index):
    """Keep plain 'for' only with a nearby product role and a plausible object."""
    before = tokens[max(0, index - 4):index]
    after = tokens[index + 1:index + 4]
    if not after or any(word in PLAIN_FOR_EXCLUSIONS for word in after):
        return False
    if after[0].isdecimal():
        # Preserve automotive patterns such as 'filter for 2006 Honda'; a
        # bare number or duration is insufficient as the relation object.
        if (len(after) < 2 or len(after[0]) != 4 or not 1900 <= int(after[0]) <= 2099
                or not any(character.isalpha() for character in after[1])):
            return False
    return (
        any(word in ROLE_HEAD_WORDS or word.rstrip("s") in ROLE_HEAD_WORDS
            or (word.endswith("ies") and word[:-3] + "y" in ROLE_HEAD_WORDS)
            for word in before)
    )


@lru_cache(maxsize=32768)
def split_roles(tokens):
    for index, word in enumerate(tokens):
        if index == 0 or index == len(tokens) - 1:
            continue
        if any(token in NEGATED_MARKERS for token in tokens[max(0, index - 2):index]):
            continue
        markers = EXPLICIT_MARKERS.get(word, ())
        if word == "for" and guarded_for(tokens, index):
            markers = (("for",),)
        for marker in markers:
            stop = index + len(marker)
            if tokens[index:stop] != marker:
                continue
            main, reference = content_words(tokens[:index]), content_words(tokens[stop:])
            if main and reference:
                return main, reference
    return content_words(tokens), frozenset()


def coverage(words, evidence, idf):
    return weighted_coverage(words, words & evidence, idf) if words else 0.0


def role_values(query, title, query_tokens, title_tokens, idf):
    """Return role-sensitive matches, active when a role clause is available."""
    query_main, query_reference = split_roles(query_tokens)
    title_main, title_reference = split_roles(title_tokens)
    if not (query_reference or title_reference):
        return (0.0,) * len(ROLE_COLUMNS)

    return (
        bool(title_reference),
        bool(query_reference),
        coverage(query_main, title_main, idf),
        coverage(query_main, title_reference, idf),
        coverage(query_main, title_reference - title_main, idf),
        coverage(query_reference, title_reference, idf),
        coverage(query_reference, title_main - title_reference, idf),
        len(title_main & query_main) / len(title_main) if title_main else 0.0,
        bool(query_reference and title_reference)
        and query_main <= title_main and query_reference <= title_reference,
    )
