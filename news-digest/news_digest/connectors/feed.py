"""RSS 2.0 and Atom connector.

feedparser normalizes both formats into the same entry shape, so one class
covers both; we instantiate it for 2+ different feeds (see sources.py).
"""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

import feedparser

from news_digest.connectors.base import Connector
from news_digest.models import Article
from news_digest.text_utils import html_to_text


def _entry_datetime(entry) -> Optional[datetime]:
    # feedparser already parsed RSS pubDate / Atom published|updated into a
    # UTC struct_time; we just convert it. Prefer "published", else "updated".
    for key in ("published_parsed", "updated_parsed"):
        st = entry.get(key)
        if st:
            return datetime(*st[:6], tzinfo=timezone.utc)
    return None


def _entry_html(entry) -> str:
    # Full content (content:encoded / Atom <content>) beats the short summary.
    content = entry.get("content")
    if content:
        return " ".join(c.get("value", "") for c in content)
    return entry.get("summary", "") or entry.get("description", "")


class FeedConnector(Connector):
    def parse(self, raw: str) -> list[Article]:
        parsed = feedparser.parse(raw)
        articles: list[Article] = []
        for entry in parsed.entries:
            art = self._make_article(
                title=html_to_text(entry.get("title", "")),
                url=entry.get("link", ""),
                published_at=_entry_datetime(entry),
                text=html_to_text(_entry_html(entry)),
            )
            if art:
                articles.append(art)
        return articles
