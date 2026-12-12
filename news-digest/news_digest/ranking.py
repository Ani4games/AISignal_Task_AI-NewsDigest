"""Score stories by recency and signal quality. Simple and explainable."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from news_digest.models import StoryCluster
from news_digest.schemas import DigestItem

HALF_LIFE_HOURS = 48  # a story loses half its recency score every 2 days
UNKNOWN_DATE_SCORE = 0.3
W_RECENCY, W_COVERAGE, W_CONFIDENCE = 0.4, 0.3, 0.3
REVIEW_PENALTY = 0.5


def recency(published: Optional[datetime], now: datetime) -> float:
    if not published:
        return UNKNOWN_DATE_SCORE
    if published.tzinfo is None:
        published = published.replace(tzinfo=timezone.utc)
    hours = max((now - published).total_seconds() / 3600, 0)
    return 0.5 ** (hours / HALF_LIFE_HOURS)


def prioritize(clusters: list[StoryCluster], now: datetime) -> list[StoryCluster]:
    """Cheap ordering BEFORE the LLM, so a call limit spends on the best stories."""
    return sorted(
        clusters,
        key=lambda c: (len(c.source_urls), recency(c.latest_published_at, now)),
        reverse=True,
    )


def score(item: DigestItem, now: datetime) -> float:
    coverage = min(len(item.source_urls), 3) / 3  # more outlets = stronger signal
    value = (
        W_RECENCY * recency(item.published_at, now)
        + W_COVERAGE * coverage
        + W_CONFIDENCE * item.confidence
    )
    return round(value * (REVIEW_PENALTY if item.needs_review else 1), 4)
