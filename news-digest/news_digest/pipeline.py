"""Day 1 orchestration: fetch all sources -> URL dedup -> story clusters."""
from __future__ import annotations

import logging
from typing import Optional

import httpx

from news_digest.connectors import Connector
from news_digest.dedup import cluster_articles, dedupe_by_url
from news_digest.models import Article, RunStats, StoryCluster

log = logging.getLogger(__name__)


def ingest(
    connectors: list[Connector], client: Optional[httpx.Client] = None
) -> tuple[list[StoryCluster], RunStats]:
    stats = RunStats()
    all_articles: list[Article] = []

    for conn in connectors:
        # One broken source must not take down the whole digest.
        try:
            items = conn.fetch(client)
        except Exception as exc:  # network error, bad XML, ...
            log.warning("source %s failed: %s", conn.name, exc)
            stats.sources_failed.append(conn.name)
            continue
        log.info("source %s -> %d items", conn.name, len(items))
        all_articles.extend(items)

    stats.items_fetched = len(all_articles)
    unique, removed = dedupe_by_url(all_articles)
    stats.url_duplicates_removed = removed

    clusters = cluster_articles(unique)
    stats.clusters = len(clusters)
    stats.duplicates_merged = len(unique) - len(clusters)
    log.info("run stats: %s", stats.model_dump())
    return clusters, stats


if __name__ == "__main__":
    # Manual smoke run against the live sources: python -m news_digest.pipeline
    import json
    from news_digest.sources import default_sources

    logging.basicConfig(level=logging.INFO)
    cl, st = ingest(default_sources())
    print(json.dumps(st.model_dump(), indent=2))
    for c in sorted(cl, key=lambda c: -len(c.articles))[:10]:
        print(f"[{len(c.articles)} src] {c.title}")
