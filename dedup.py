"""Two-level deduplication.

Level 1 (exact):  same normalized URL -> keep one (cheap, certain).
Level 2 (fuzzy):  different URLs about the same EVENT -> one StoryCluster.

Fuzzy matching uses lexical similarity (no embeddings / vector DB, per scope
guardrails) combined from:
  - title Jaccard overlap        (headlines about one event share key words)
  - TF-IDF cosine on body text   (rare words like company names weigh more)
plus two safety guards against false merges:
  - entity guard: titles must share a proper noun (so "Acme raises $20M" and
    "Beta raises $20M" never merge just because the template words match)
  - time window: stories far apart in time are different events
"""
from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from datetime import timedelta

from news_digest.models import Article, StoryCluster
from news_digest.url_utils import normalize_url

_TOKEN = re.compile(r"[a-z0-9$%.]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by",
    "from", "is", "are", "was", "were", "be", "as", "its", "it", "this", "that", "has",
    "have", "had", "will", "after", "says", "said", "new", "over", "into", "up", "out",
}
# Capitalized words that are NOT entities (headline verbs / generic nouns).
_NON_ENTITIES = {
    "raises", "raise", "series", "seed", "funding", "round", "launches", "startup",
    "ceo", "cto", "cfo", "vp", "hires", "names", "appoints", "joins", "ai", "the",
    "a", "an", "how", "why", "what", "report", "exclusive", "is", "as",
}

TITLE_WEIGHT = 0.5
TEXT_WEIGHT = 0.5
SIMILARITY_THRESHOLD = 0.45
MAX_TIME_GAP = timedelta(days=3)


# "$20 million", "$20M", "$20m" should all be one token ("$20m") so the same
# funding amount reported in different styles still matches across outlets.
_MONEY = re.compile(r"\$\s?(\d+(?:\.\d+)?)\s?(million|billion|m|b|bn)\b", re.I)


def _normalize_money(text: str) -> str:
    def repl(m: re.Match) -> str:
        unit = "m" if m.group(2).lower() in ("million", "m") else "b"
        return f"${m.group(1)}{unit}"
    return _MONEY.sub(repl, text)


def tokens(text: str) -> list[str]:
    text = _normalize_money(text)
    return [t.strip(".") for t in _TOKEN.findall(text.lower()) if t.strip(".") not in _STOPWORDS]


def _entities(title: str) -> set[str]:
    """Capitalized, non-generic words in a headline ~ company/person names."""
    words = re.findall(r"\b[A-Z][A-Za-z0-9]+\b", title)
    return {w.lower() for w in words if w.lower() not in _NON_ENTITIES}


def _jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def dedupe_by_url(articles: list[Article]) -> tuple[list[Article], int]:
    """Level 1. When two records share a URL keep the one with more text."""
    best: dict[str, Article] = {}
    for art in articles:
        key = normalize_url(art.url)
        if key not in best or len(art.clean_text) > len(best[key].clean_text):
            best[key] = art
    return list(best.values()), len(articles) - len(best)


def _tfidf_vectors(articles: list[Article]) -> list[dict[str, float]]:
    # Only the first ~1500 chars: the lede carries the event; the tail adds noise.
    docs = [Counter(tokens(f"{a.title} {a.clean_text[:1500]}")) for a in articles]
    df: Counter = Counter()
    for d in docs:
        df.update(d.keys())
    n = len(docs)
    # Smoothed IDF (+1): without it, words present in every document get weight 0,
    # which wipes out the signal on small batches (a real bug we hit in testing).
    return [{t: c * (math.log((1 + n) / (1 + df[t])) + 1.0) for t, c in d.items()} for d in docs]


def _similar(i: int, j: int, arts, title_sets, ents, vecs) -> bool:
    a, b = arts[i], arts[j]
    # Time guard: only applies when both dates are known.
    if a.published_at and b.published_at and abs(a.published_at - b.published_at) > MAX_TIME_GAP:
        return False
    # Entity guard: if both headlines name entities, they must share one.
    if ents[i] and ents[j] and not (ents[i] & ents[j]):
        return False
    score = TITLE_WEIGHT * _jaccard(title_sets[i], title_sets[j]) + TEXT_WEIGHT * _cosine(vecs[i], vecs[j])
    return score >= SIMILARITY_THRESHOLD


def cluster_articles(articles: list[Article]) -> list[StoryCluster]:
    """Level 2. Group similar articles using union-find (connected components).

    Union-find means if A~B and B~C, all three end up together even if A and C
    are not directly similar, which matches how follow-up coverage chains.
    """
    n = len(articles)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path compression
            x = parent[x]
        return x

    title_sets = [set(tokens(a.title)) for a in articles]
    ents = [_entities(a.title) for a in articles]
    vecs = _tfidf_vectors(articles)

    for i in range(n):
        for j in range(i + 1, n):
            if find(i) != find(j) and _similar(i, j, articles, title_sets, ents, vecs):
                parent[find(j)] = find(i)

    groups: dict[int, list[Article]] = {}
    for idx, art in enumerate(articles):
        groups.setdefault(find(idx), []).append(art)

    clusters = []
    for members in groups.values():
        # Representative = the article with the most text (richest source).
        lead = max(members, key=lambda a: len(a.clean_text))
        cid = hashlib.sha1("|".join(sorted(a.url for a in members)).encode()).hexdigest()[:12]
        clusters.append(StoryCluster(cluster_id=cid, title=lead.title, articles=members))
    return clusters
