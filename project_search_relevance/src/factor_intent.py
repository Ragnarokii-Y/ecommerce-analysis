"""Text evidence for explicit specifications, device intent, and exclusions."""

from collections import defaultdict
from functools import lru_cache
import re

from .features import UNIT_SPEC, UNITS


INTENT_COLUMNS = [
    "unit_conflict_rate",
    "unit_no_comparable_rate",
    "device_version_match",
    "device_version_conflict",
    "device_intent_accessory_title",
    "accessory_intent_device_title",
    "accessory_type_match",
    "title_explicitly_excludes_query_term",
    "title_explicitly_includes_query_exclusion",
    "pack_quantity_match",
    "pack_quantity_conflict",
]

DEVICE_VERSIONS = (
    ("iphone", re.compile(r"\biphone\s*-?\s*([0-9]{1,2})(?![\w.])")),
    ("pixel", re.compile(r"\bpixel\s*-?\s*([0-9]{1,2}a?)(?![\w.])")),
    ("oneplus", re.compile(r"\bone\s*plus\s*-?\s*([0-9]{1,2})(?![\w.])")),
    ("galaxy", re.compile(r"\bgalaxy\s+((?:[sa]|note)\s*-?\s*[0-9]{1,2})(?![\w.])")),
)
DEVICE_WORDS = frozenset({
    "phone", "phones", "smartphone", "smartphones", "iphone", "android", "galaxy",
    "ipad", "tablet", "tablets", "laptop", "laptops", "macbook", "kindle",
    "camera", "cameras", "headphones", "earbuds", "airpods", "pixel", "oneplus",
})
ACCESSORY_WORDS = {
    "case": "case", "cases": "case", "cover": "cover", "covers": "cover",
    "sleeve": "sleeve", "sleeves": "sleeve", "protector": "protector",
    "protectors": "protector", "charger": "charger", "chargers": "charger",
    "adapter": "adapter", "adapters": "adapter", "cable": "cable",
    "cables": "cable", "cradle": "cradle", "cradles": "cradle",
    "holder": "holder", "holders": "holder",
}
ACCESSORY_PHRASES = {
    ("screen", "protector"): "protector", ("screen", "protectors"): "protector",
    ("charging", "cable"): "cable", ("charging", "cables"): "cable",
    ("charging", "adapter"): "adapter", ("charging", "adapters"): "adapter",
}
PACK_QUANTITY = re.compile(
    r"\b(?:pack|set|box)\s+of\s+([1-9][0-9]{0,3})\b"
    r"|\b([1-9][0-9]{0,3})[\s-]*(?:packs?|count|ct|pcs|pieces)\b"
)
EXCLUSION_CUES = frozenset({"no", "without", "exclude", "excludes", "excluding"})
INCLUSION_CUES = frozenset({"with", "include", "includes", "including"})
DETERMINERS = frozenset({"a", "an", "the", "any", "built-in"})
TERM_BOUNDARIES = frozenset({"and", "or", "for", "of", "in", "with", "without", "not"})
TERM_ALIASES = {
    "mic": "microphone", "mics": "microphone", "microphones": "microphone",
    "batteries": "battery", "rims": "rim", "wires": "wire",
}


def values_by_unit(text):
    specifications = defaultdict(set)
    for value, unit in UNIT_SPEC.findall(text):
        specifications[UNITS.get(unit, "in")].add(float(value))
    return specifications


def versions_by_family(text):
    versions = defaultdict(set)
    for family, pattern in DEVICE_VERSIONS:
        for match in pattern.finditer(text):
            versions[family].add(re.sub(r"[\s-]", "", match[1]))
    return versions


def accessory_kinds(tokens, device):
    kinds = set()
    for index, token in enumerate(tokens):
        kind = ACCESSORY_PHRASES.get(tokens[index:index + 2])
        if kind is None and device and token in ACCESSORY_WORDS:
            neighbors = tokens[max(0, index - 5):index + 6]
            if DEVICE_WORDS.intersection(neighbors):
                kind = ACCESSORY_WORDS[token]
        # A device title that explicitly includes an accessory is not by
        # itself evidence that the primary item is an accessory.
        leading_words = tokens[max(0, index - 4):index]
        if kind and not (INCLUSION_CUES | EXCLUSION_CUES).intersection(leading_words):
            kinds.add(kind)
    return kinds


def quantity_values(text):
    return {int(prefix or suffix) for prefix, suffix in PACK_QUANTITY.findall(text)}


def term_key(token):
    return TERM_ALIASES.get(token, token)


def following_term(tokens, index):
    for token in tokens[index + 1:index + 4]:
        if token in TERM_BOUNDARIES:
            return ""
        if token not in DETERMINERS:
            return term_key(token)
    return ""


def explicit_exclusions(tokens):
    terms = set()
    for index, token in enumerate(tokens):
        if token in EXCLUSION_CUES:
            terms.add(following_term(tokens, index))
        if token.endswith("-free") and token != "-free":
            terms.add(term_key(token[:-5]))
        if token == "free":
            if tokens[index + 1:index + 2] == ("of",):
                terms.add(following_term(tokens, index + 1))
            elif index and tokens[index - 1] not in TERM_BOUNDARIES:
                terms.add(term_key(tokens[index - 1]))
        if tokens[index + 1:index + 3] == ("not", "included"):
            terms.add(term_key(token))
    terms.discard("")
    return terms


def explicit_inclusions(tokens):
    terms = {following_term(tokens, index) for index, token in enumerate(tokens)
             if token in INCLUSION_CUES}
    terms.update(term_key(tokens[index + 2]) for index in range(len(tokens) - 2)
                 if tokens[index:index + 2] == ("built", "in"))
    terms.discard("")
    return terms


@lru_cache(maxsize=32768)
def query_signals(query, tokens):
    device = bool(DEVICE_WORDS.intersection(tokens))
    return (
        values_by_unit(query), versions_by_family(query), device,
        accessory_kinds(tokens, device), explicit_exclusions(tokens), quantity_values(query),
    )


def intent_values(query, title, query_tokens, title_tokens):
    """Return one value per intent column from normalized, tokenized text."""
    specifications, versions, query_device, query_kinds, exclusions, quantities = query_signals(
        query, query_tokens,
    )
    conflict_rate = no_comparable_rate = 0.0
    if specifications:
        candidate = values_by_unit(title)
        comparable_units = specifications.keys() & candidate.keys()
        conflicting_units = sum(specifications[unit].isdisjoint(candidate[unit])
                                for unit in comparable_units)
        conflict_rate = conflicting_units / len(specifications)
        no_comparable_rate = (len(specifications) - len(comparable_units)) / len(specifications)

    version_match = version_conflict = False
    if versions:
        candidate = versions_by_family(title)
        shared_families = versions.keys() & candidate.keys()
        version_match = any(not versions[family].isdisjoint(candidate[family])
                            for family in shared_families)
        version_conflict = bool(shared_families) and all(
            versions[family].isdisjoint(candidate[family]) for family in shared_families
        )

    title_device = bool(DEVICE_WORDS.intersection(title_tokens))
    title_kinds = accessory_kinds(title_tokens, title_device)
    rejects_exclusion = confirms_exclusion = False
    if exclusions:
        confirms_exclusion = not exclusions.isdisjoint(explicit_exclusions(title_tokens))
        rejects_exclusion = not exclusions.isdisjoint(explicit_inclusions(title_tokens))

    pack_match = pack_conflict = False
    if quantities:
        candidate = quantity_values(title)
        pack_match = not quantities.isdisjoint(candidate)
        pack_conflict = bool(candidate) and not pack_match

    return (
        conflict_rate, no_comparable_rate, version_match, version_conflict,
        query_device and not query_kinds and bool(title_kinds),
        bool(query_kinds) and title_device and not title_kinds,
        not query_kinds.isdisjoint(title_kinds),
        confirms_exclusion, rejects_exclusion, pack_match, pack_conflict,
    )
