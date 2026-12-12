"""Connector interface.

Every source is a Connector with two separated steps:
  - fetch_raw():  does network I/O (the only part that needs the internet)
  - parse(raw):   pure function, raw text -> list[Article]

Keeping parse() pure is what lets the tests run on saved fixtures without HTTP.
"""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional

import httpx

from news_digest.models import Article
from news_digest.url_utils import normalize_url

log = logging.getLogger(__name__)

DEFAULT_UA = os.getenv("USER_AGENT", "NewsDigestBot/0.1")
DEFAULT_TIMEOUT = float(os.getenv("HTTP_TIMEOUT_SECONDS", "15"))


class Connector(ABC):
    def __init__(self, name: str, url: str):
        self.name = name
        self.url = url

    def fetch_raw(self, client: Optional[httpx.Client] = None) -> str:
        """GET the source. A caller may inject a client (tests inject a mock)."""
        own = client is None
        client = client or httpx.Client(
            timeout=DEFAULT_TIMEOUT, follow_redirects=True, headers={"User-Agent": DEFAULT_UA}
        )
        try:
            resp = client.get(self.url)
            resp.raise_for_status()
            return resp.text
        finally:
            if own:
                client.close()

    @abstractmethod
    def parse(self, raw: str) -> list[Article]:
        """Turn the raw payload into cleaned Articles. Must never raise on bad items."""

    def fetch(self, client: Optional[httpx.Client] = None) -> list[Article]:
        return self.parse(self.fetch_raw(client))

    # ---- helper shared by subclasses --------------------------------------
    def _make_article(
        self, title: str, url: str, published_at: Optional[datetime], text: str
    ) -> Optional[Article]:
        """Validate + normalize one item. Returns None for unusable items.

        Missing title or URL means we cannot cite the story, so we drop it
        (graceful handling of missing fields: skip the item, keep the run).
        """
        title = (title or "").strip()
        url = normalize_url(url)
        if not title or not url:
            return None
        if published_at is not None and published_at.tzinfo is None:
            # Treat naive timestamps as UTC so comparisons never raise.
            published_at = published_at.replace(tzinfo=timezone.utc)
        return Article(
            title=title, url=url, published_at=published_at,
            source_name=self.name, clean_text=text or "",
        )
