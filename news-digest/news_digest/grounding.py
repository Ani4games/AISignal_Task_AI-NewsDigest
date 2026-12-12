"""Anti-hallucination check: no LLM, just string and number matching.

Every claim that can be checked mechanically is looked up in the same text the
model was given. A failure does not delete the item; it sets needs_review so a
human editor decides.

Limit (say this in the review call): this proves a name or number APPEARS in the
source, not that it is used correctly. "A raised $5M from B" with A and B swapped
would still pass.
"""
from __future__ import annotations

import re
import unicodedata

from news_digest.schemas import REQUIRED_FIELDS, Extraction, Section
from news_digest.url_utils import normalize_url

LOW_CONFIDENCE = 0.6

_MULTIPLIER = {
    "k": 1e3, "thousand": 1e3, "lakh": 1e5, "m": 1e6, "mn": 1e6, "million": 1e6,
    "crore": 1e7, "b": 1e9, "bn": 1e9, "billion": 1e9, "t": 1e12, "trillion": 1e12,
}
_NUMBER = re.compile(
    r"([$€£₹])?\s?(\d+(?:,\d{2,3})*(?:\.\d+)?)"
    r"(?:\s?(thousand|million|billion|trillion|crore|lakh|mn|bn|k|m|b|t)\b)?",
    re.I,
)
# Titles that are written both ways in real articles.
_ROLE_ALIASES = {
    "ceo": "chief executive officer", "cto": "chief technology officer",
    "cfo": "chief financial officer", "coo": "chief operating officer",
    "cmo": "chief marketing officer", "cpo": "chief product officer",
    "vp": "vice president",
}


def normalize(text: str) -> str:
    """Lowercase, drop accents and punctuation: 'Zoë, Inc.' -> 'zoe inc'."""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def mentions(phrase: str, haystack: str) -> bool:
    """Whole-word match, so 'Ann' does not match inside 'announced'."""
    needle = normalize(phrase)
    return bool(needle) and f" {needle} " in f" {haystack} "


def numbers(text: str) -> set[tuple[str, float]]:
    """All numbers as (currency, value), so '$20M' equals '$20 million'."""
    found = set()
    for currency, digits, unit in _NUMBER.findall(text):
        value = float(digits.replace(",", "")) * _MULTIPLIER.get(unit.lower(), 1)
        found.add((currency, round(value, 2)))
    return found


def unsupported_numbers(claim: str, source: str) -> bool:
    """True if the claim contains a number (or currency) the source does not."""
    in_source = numbers(source)
    values = {value for _, value in in_source}
    return any(
        (cur, val) not in in_source if cur else val not in values
        for cur, val in numbers(claim)
    )


def _role_supported(role: str, haystack: str) -> bool:
    """Every meaningful word of the role must appear (order may differ)."""
    words = set(haystack.split())
    for short, long in _ROLE_ALIASES.items():
        if short in words:
            words |= set(long.split())
        if mentions(long, haystack):
            words.add(short)
    skip = {"of", "the", "and", "a", "an", "at", "new", "for"}
    return all(w in words for w in normalize(role).split() if w not in skip)


def check(ex: Extraction, source: str, source_urls: list[str]) -> list[str]:
    """Return the reasons this item needs review (empty list = grounded)."""
    reasons: list[str] = []
    haystack = normalize(source)

    for name in REQUIRED_FIELDS[ex.section]:
        if not getattr(ex, name):
            reasons.append(f"missing {name}")

    for name in ("company", "person"):
        value = getattr(ex, name)
        if value and not mentions(value, haystack):
            reasons.append(f"{name} '{value}' not found in sources")
    for investor in ex.investors or []:
        if not mentions(investor, haystack):
            reasons.append(f"investor '{investor}' not found in sources")
    for name in ("round", "stage"):
        value = getattr(ex, name)
        if value and not mentions(value, haystack):
            reasons.append(f"{name} '{value}' not found in sources")
    roles = [ex.previous_role, ex.new_role, *(ex.notable_roles or [])]
    for role in roles:
        if role and not _role_supported(role, haystack):
            reasons.append(f"role '{role}' not found in sources")

    if ex.amount and (not numbers(ex.amount) or unsupported_numbers(ex.amount, source)):
        reasons.append(f"amount '{ex.amount}' not found in sources")
    for name in ("summary", "what_they_do", "why_it_matters"):
        value = getattr(ex, name)
        if value and unsupported_numbers(value, source):
            reasons.append(f"{name} contains a number not in sources")

    if ex.apply_or_source_url and normalize_url(ex.apply_or_source_url) not in source_urls:
        reasons.append("apply_or_source_url is not one of the source links")
    if ex.section == Section.SPOTLIGHT and len(source_urls) < 2:
        reasons.append("spotlight has only one source")
    if ex.confidence < LOW_CONFIDENCE:
        reasons.append("low model confidence")
    return reasons
