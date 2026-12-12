"""Day 2 orchestration: clusters -> extract -> ground -> filter -> rank.

Run: python -m news_digest.day2
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from news_digest import grounding, ranking
from news_digest.extract import extract, source_text
from news_digest.llm import LLMClient, LLMError, client_from_env
from news_digest.models import StoryCluster
from news_digest.schemas import SECTION_FIELDS, DigestItem, LLMStats, Section

log = logging.getLogger(__name__)


def process(
    clusters: list[StoryCluster], client: LLMClient, *,
    max_clusters: int = 25, top_n: int = 10, now: Optional[datetime] = None,
) -> tuple[list[DigestItem], LLMStats]:
    now = now or datetime.now(timezone.utc)
    stats = LLMStats()
    items: list[DigestItem] = []
    ordered = ranking.prioritize(clusters, now)
    stats.clusters_skipped_over_limit = max(len(ordered) - max_clusters, 0)

    for cluster in ordered[:max_clusters]:
        try:
            ex = extract(cluster, client, stats)
        except LLMError as exc:  # one bad story must not stop the run
            log.warning("skipping '%s': %s", cluster.title, exc)
            stats.llm_failures += 1
            continue
        if ex.section == Section.IRRELEVANT:
            stats.irrelevant_dropped += 1
            continue

        urls = cluster.source_urls  # from OUR data, never from the model
        reasons = grounding.check(ex, source_text(cluster), urls)
        fields = {name: getattr(ex, name) for name in SECTION_FIELDS[ex.section]}
        if ex.section == Section.HIRING:
            # Replace a missing or invented link with a real source link.
            link = ex.apply_or_source_url
            if not link or "apply_or_source_url is not one of the source links" in reasons:
                fields["apply_or_source_url"] = urls[0]
        item = DigestItem(
            cluster_id=cluster.cluster_id, section=ex.section, headline=cluster.title,
            fields=fields, source_urls=urls, published_at=cluster.latest_published_at,
            confidence=ex.confidence, needs_review=bool(reasons), review_reasons=reasons,
        )
        item.score = ranking.score(item, now)
        items.append(item)

    items = sorted(items, key=lambda i: i.score, reverse=True)[:top_n]
    stats.items_published = len(items)
    stats.items_needing_review = sum(i.needs_review for i in items)
    # Prices differ by provider and change often, so they come from .env.
    stats.estimated_cost_usd = round(
        stats.input_tokens / 1e6 * float(os.getenv("LLM_PRICE_INPUT_PER_M", "0"))
        + stats.output_tokens / 1e6 * float(os.getenv("LLM_PRICE_OUTPUT_PER_M", "0")),
        6,
    )
    return items, stats


def load_env(path: str = ".env") -> None:
    """Minimal .env reader (avoids one more dependency). Real env vars win."""
    file = Path(path)
    if not file.exists():
        return
    for line in file.read_text(encoding="utf-8-sig").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and not key.startswith("#"):
            value = value.split(" #")[0].strip().strip("\"'")  # drop inline comments
            if value:
                os.environ.setdefault(key.strip(), value)


def main() -> None:
    from news_digest.pipeline import ingest
    from news_digest.sources import default_sources

    logging.basicConfig(level=logging.INFO)
    load_env()
    client = client_from_env()  # fail on a missing key before fetching anything
    clusters, run_stats = ingest(default_sources())
    items, llm_stats = process(
        clusters, client,
        max_clusters=int(os.getenv("LLM_MAX_CLUSTERS", "25")),
        top_n=int(os.getenv("TOP_N", "10")),
    )
    out = Path("data/day2_items.json")
    out.parent.mkdir(exist_ok=True)
    payload = {
        "run_stats": run_stats.model_dump(),
        "llm_stats": llm_stats.model_dump(),
        "items": [i.model_dump(mode="json") for i in items],
    }
    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(payload["llm_stats"], indent=2))
    for i in items:
        flag = " [REVIEW]" if i.needs_review else ""
        print(f"{i.score:.2f} {i.section.value:18} {i.headline}{flag}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
