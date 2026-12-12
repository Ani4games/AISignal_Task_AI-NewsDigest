"""Day 3: the end-to-end run. ingest -> extract/ground/rank -> edition -> store.

Run: python -m news_digest.day3
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from news_digest.day2 import load_env, process
from news_digest.digest import build_edition, to_markdown
from news_digest.llm import LLMClient, client_from_env
from news_digest.models import RunStats, StoryCluster
from news_digest.store import EditionStore

log = logging.getLogger(__name__)


class GenerationError(Exception):
    """Raised instead of saving a broken edition over a good one."""


def generate(
    *, store: Optional[EditionStore] = None, client: Optional[LLMClient] = None,
    clusters: Optional[list[StoryCluster]] = None, run_stats: Optional[RunStats] = None,
    out_dir: str = "data",
) -> dict:
    """Every dependency can be injected, so tests need no network and no key."""
    load_env()
    client = client or client_from_env()  # fail on a missing key before fetching
    if clusters is None:
        # Imported here so USER_AGENT / timeout from .env are already loaded.
        from news_digest.pipeline import ingest
        from news_digest.sources import default_sources

        clusters, run_stats = ingest(default_sources())
    run_stats = run_stats or RunStats(clusters=len(clusters))

    now = datetime.now(timezone.utc)
    items, llm = process(
        clusters, client, now=now,
        max_clusters=int(os.getenv("LLM_MAX_CLUSTERS", "25")),
        top_n=int(os.getenv("TOP_N", "10")),
    )
    if not clusters:
        raise GenerationError("no stories fetched; check the network and sources")
    if llm.llm_failures and llm.llm_failures >= min(len(clusters), int(os.getenv("LLM_MAX_CLUSTERS", "25"))):
        raise GenerationError("every LLM call failed; check the provider and rate limits")

    stats = {**run_stats.model_dump(), **llm.model_dump()}
    stats["items_published"] = sum(not i.needs_review for i in items)  # what readers see
    edition = build_edition(items, stats, now)
    markdown = to_markdown(edition)

    (store or EditionStore()).save(edition, markdown)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "edition.json").write_text(json.dumps(edition, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "edition.md").write_text(markdown, encoding="utf-8")

    log.info(
        "run summary: fetched=%s merged=%s published=%s review=%s tokens=%s/%s cost=$%s",
        stats["items_fetched"], stats["duplicates_merged"], stats["items_published"],
        stats["items_needing_review"], stats["input_tokens"], stats["output_tokens"],
        stats["estimated_cost_usd"],
    )
    return edition


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    edition = generate()
    print(json.dumps(edition["run_stats"], indent=2))
    print("saved data/edition.md and data/edition.json")


if __name__ == "__main__":
    main()
