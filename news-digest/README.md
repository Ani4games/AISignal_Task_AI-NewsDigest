# Automated News Gathering & Digest Pipeline

Collects tech and startup news, merges duplicate stories, extracts structured facts
with an LLM, checks them against the source text and publishes a digest.

## Setup (Python 3.13)

    pip install -r requirements.txt
    copy .env.example .env      # macOS/Linux: cp .env.example .env
    # add your API key to .env

## Run

    pytest -q                        # offline, no API key needed
    python -m news_digest.day3       # writes data/edition.md and data/edition.json
    uvicorn news_digest.api:app      # API on http://127.0.0.1:8000
    python -m news_digest.demo_dedup # offline dedup demo (fictional data)

| Endpoint | What it does |
|---|---|
| `POST /editions/generate` | Runs the pipeline and saves a new edition |
| `GET /editions/latest` | Latest edition as JSON (`?format=md` for Markdown) |

## Pipeline

1. **Ingest:** two feeds (TechCrunch Startups, The Verge) and one HTML page (Crunchbase News).
2. **Deduplicate:** normalized URL first, then title overlap + TF-IDF cosine similarity,
   with a shared-name check and a 3-day window to avoid false merges.
3. **Extract:** one LLM call per story with a strict JSON schema, validated by Pydantic,
   with one repair attempt.
4. **Ground:** names, amounts, roles and numbers must appear in the source text.
   Failures set `needs_review`.
5. **Rank:** 40% recency, 30% source count, 30% model confidence; flagged items are halved.
6. **Publish:** flagged items are left out of `edition.md` and listed under `review_queue`
   in `edition.json`.

## Design choices

- **One flat schema:** classification and extraction in a single call; strict structured
  output does not accept a top-level union.
- **Source links come from our data**, never from the model.
- **Lexical similarity, not embeddings:** enough for this scale and easy to explain.
- **A run where every LLM call fails is not saved**, so a good edition is not replaced.

## Limits and next steps

- Grounding proves a name or number appears in the source, not that it is used correctly.
- Only the highest-priority stories reach the LLM (`LLM_MAX_CLUSTERS`).
- Crunchbase refuses article pages (403), so only its listing teasers are used.
- No dedicated hiring or talent source yet, so those sections are often empty.
- Next: more sources, claim-level checks, history so stories are not repeated across editions.
- The API has no authentication; run it locally only.
