"""Core data models shared by every stage of the pipeline.

Pydantic gives us validation for free: a connector that returns garbage fails
loudly here instead of corrupting dedup or the LLM stage later.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class Article(BaseModel):
    """One cleaned item from one source (the record the spec asks for)."""

    title: str
    url: str  # already normalized (no utm_* etc.) so it can be used as an ID
    published_at: Optional[datetime] = None  # None when the source gives no date
    source_name: str
    clean_text: str = ""  # plain text, no HTML/navbars/ads


class StoryCluster(BaseModel):
    """Several articles about the same event, merged into a single story."""

    cluster_id: str
    # The representative headline: the title of the best article (longest text).
    title: str
    articles: list[Article] = Field(default_factory=list)

    @property
    def source_urls(self) -> list[str]:
        """Every link for this story, deduplicated, order preserved."""
        return list(dict.fromkeys(a.url for a in self.articles))

    @property
    def latest_published_at(self) -> Optional[datetime]:
        """Newest timestamp in the cluster; used for recency ranking on Day 2."""
        dates = [a.published_at for a in self.articles if a.published_at]
        return max(dates) if dates else None

    @property
    def combined_text(self) -> str:
        """All article texts joined; this is what we feed to the LLM on Day 2."""
        return "\n\n".join(a.clean_text for a in self.articles if a.clean_text)


class RunStats(BaseModel):
    """Basic run log required by the spec (Day 3 adds LLM token/cost fields)."""

    items_fetched: int = 0
    items_skipped_invalid: int = 0
    url_duplicates_removed: int = 0
    clusters: int = 0
    duplicates_merged: int = 0  # articles folded into an existing cluster
    sources_failed: list[str] = Field(default_factory=list)
