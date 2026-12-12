# News Digest Pipeline

Automated tech/startup news gathering and digest pipeline (AI Engineer Intern trial).

## Status
- [x] Day 1: multi-source ingestion + deduplication
- [ ] Day 2: LLM extraction, fact grounding, filter and rank
- [ ] Day 3: edition.md/json, FastAPI endpoints, final tests, demo video

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env
python -m pytest -q          # offline: uses saved fixtures, no API keys needed
python -m news_digest.pipeline   # live run against the configured sources
```

## Layout
```
news_digest/
  models.py          Article, StoryCluster, RunStats (Pydantic)
  url_utils.py       normalize_url (strips utm_*, fragments, www., trailing slash)
  text_utils.py      HTML -> clean text (drops nav/ads/footers)
  connectors/        base (fetch_raw + pure parse), feed (RSS+Atom), html_listing
  sources.py         the configured source list (2 feeds + 1 HTML page)
  dedup.py           exact URL dedup, then fuzzy story clustering
  pipeline.py        ingest(): fetch -> dedup -> clusters + run stats
tests/               fixtures (RSS, Atom, HTML) + test_day1.py
```

## Design notes (Day 1)
**Connectors.** Each one splits `fetch_raw()` (network) from `parse()` (pure), so tests
run on saved fixtures. Items missing a title or URL are skipped; a missing or
unparseable date becomes `None`. One failing source is logged and skipped, not fatal.

**Deduplication.**
1. Exact: normalized URL equality; keeps the copy with more text.
2. Fuzzy: score = 0.5 * title Jaccard + 0.5 * TF-IDF cosine on the lede, threshold 0.45,
   grouped with union-find so chained follow-ups end up in one cluster.
   Two guards prevent false merges: titles must share a proper-noun entity (so
   "Acme raises $20M" and "Beta raises $20M" stay separate), and articles more than
   3 days apart never merge. Money is normalized so "$20 million" matches "$20M".
   No embeddings or vector DB (out of scope); upgrading the similarity function is
   a one-function change in `dedup.py`.
