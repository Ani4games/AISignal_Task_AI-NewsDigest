"""Connector for an HTML news/blog listing page (no feed available).

Config-driven: each site gets CSS selectors for the item card, title/link and
date, so adding a new site is configuration, not new code.
Optionally follows each link to pull the full article body.
"""
from __future__ import annotations

from datetime import datetime
from typing import Optional
from urllib.parse import urljoin

import httpx
from bs4 import BeautifulSoup
from dateutil import parser as dateparser

from news_digest.connectors.base import Connector
from news_digest.models import Article
from news_digest.text_utils import collapse_whitespace, extract_article_text, html_to_text


def _parse_date(value: str) -> Optional[datetime]:
    try:
        return dateparser.parse(value) if value else None
    except (ValueError, OverflowError):
        return None  # unparseable date -> treat as missing, don't crash


class HTMLListingConnector(Connector):
    def __init__(
        self, name: str, url: str, *,
        item_selector: str = "article",
        link_selector: str = "a[href]",
        title_selector: Optional[str] = None,  # defaults to the link's text
        date_selector: str = "time",
        summary_selector: str = "p",
        fetch_full_text: bool = False,
        max_items: int = 30,
    ):
        super().__init__(name, url)
        self.item_selector = item_selector
        self.link_selector = link_selector
        self.title_selector = title_selector
        self.date_selector = date_selector
        self.summary_selector = summary_selector
        self.fetch_full_text = fetch_full_text
        self.max_items = max_items

    def parse(self, raw: str) -> list[Article]:
        soup = BeautifulSoup(raw, "html.parser")
        articles: list[Article] = []
        for card in soup.select(self.item_selector)[: self.max_items]:
            link = card.select_one(self.link_selector)
            if not link or not link.get("href"):
                continue  # card without a link can't be cited
            title_el = card.select_one(self.title_selector) if self.title_selector else link
            title = collapse_whitespace((title_el or link).get_text(" "))

            date_el = card.select_one(self.date_selector)
            # <time datetime="..."> is machine-readable; fall back to visible text.
            raw_date = (date_el.get("datetime") or date_el.get_text(" ")) if date_el else ""

            summary_el = card.select_one(self.summary_selector)
            summary = html_to_text(str(summary_el)) if summary_el else ""

            art = self._make_article(
                title=title,
                url=urljoin(self.url, link["href"]),  # hrefs are often relative
                published_at=_parse_date(raw_date),
                text=summary,
            )
            if art:
                articles.append(art)
        return articles

    def fetch(self, client: Optional[httpx.Client] = None) -> list[Article]:
        articles = super().fetch(client)
        if not self.fetch_full_text:
            return articles
        # Enrich each stub with the full article body. A failing article page
        # must not kill the run, so keep the listing summary on error.
        for art in articles:
            try:
                resp = (client or httpx).get(art.url, timeout=15, follow_redirects=True)
                resp.raise_for_status()
                body = extract_article_text(resp.text)
                if body:
                    art.clean_text = body
            except httpx.HTTPError:
                continue
        return articles
