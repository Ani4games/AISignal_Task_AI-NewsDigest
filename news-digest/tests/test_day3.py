"""Day 3 tests: edition building, storage and the API, all offline."""
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from news_digest.api import create_app
from news_digest.day3 import GenerationError, generate
from news_digest.dedup import cluster_articles, dedupe_by_url
from news_digest.demo_dedup import SAMPLES
from news_digest.digest import build_edition, to_markdown
from news_digest.llm import LLMError, LLMResponse
from news_digest.models import Article, StoryCluster
from news_digest.schemas import DigestItem, Section
from news_digest.store import EditionStore

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)


def item(review=False, headline="Acme raises $20M"):
    return DigestItem(
        cluster_id="c", section=Section.FUNDRAISING, headline=headline,
        fields={"company": "Acme", "amount": "$20M", "round": None,
                "investors": ["X", "Y"], "summary": "Acme raised $20M."},
        source_urls=["https://a.com/1"], confidence=0.9, needs_review=review,
    )


def test_review_items_are_held_back_from_the_newsletter():
    edition = build_edition([item(), item(review=True, headline="Shaky story")], {}, NOW)
    text = to_markdown(edition)
    assert "Acme raises" in text and "Shaky story" not in text
    assert edition["review_queue"][0]["headline"] == "Shaky story"


def test_markdown_omits_missing_fields_and_empty_sections():
    text = to_markdown(build_edition([item()], {}, NOW))
    assert "Round" not in text and "Startups Hiring" not in text
    assert "- **Investors:** X, Y" in text and "<https://a.com/1>" in text


def test_store_returns_the_newest_edition(tmp_path):
    store = EditionStore(str(tmp_path / "e.db"))
    assert store.latest() is None
    store.save({"generated_at": "1"}, "old")
    store.save({"generated_at": "2"}, "new")
    assert store.latest()[2] == "new"


class FakeLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, messages, schema):
        if isinstance(self.reply, Exception):
            raise self.reply
        return LLMResponse(self.reply, 10, 5)


def one_cluster():
    art = Article(title="Acme raises $20M", url="https://a.com/1", source_name="A",
                  clean_text="Acme raised $20 million.", published_at=NOW)
    return [StoryCluster(cluster_id="c", title=art.title, articles=[art])]


REPLY = '{"section":"fundraising","confidence":0.9,"company":"Acme","amount":"$20M","summary":"Acme raised $20M."}'


def test_generate_writes_files_and_stats(tmp_path):
    store = EditionStore(str(tmp_path / "e.db"))
    edition = generate(store=store, client=FakeLLM(REPLY), clusters=one_cluster(), out_dir=str(tmp_path))
    assert edition["run_stats"]["items_published"] == 1
    assert edition["run_stats"]["input_tokens"] == 10
    assert (tmp_path / "edition.md").exists() and (tmp_path / "edition.json").exists()
    assert store.latest()


def test_failed_run_does_not_overwrite_a_good_edition(tmp_path):
    store = EditionStore(str(tmp_path / "e.db"))
    with pytest.raises(GenerationError):
        generate(store=store, client=FakeLLM(LLMError("down")), clusters=one_cluster(), out_dir=str(tmp_path))
    assert store.latest() is None


def test_api_generate_then_latest(tmp_path):
    def fake_generator(store):
        edition = build_edition([item()], {}, NOW)
        store.save(edition, to_markdown(edition))
        return edition

    api = TestClient(create_app(EditionStore(str(tmp_path / "e.db")), fake_generator))
    assert api.get("/editions/latest").status_code == 404
    assert api.post("/editions/generate").status_code == 200
    assert api.get("/editions/latest").json()["title"].startswith("Startup Digest")
    assert api.get("/editions/latest?format=md").text.startswith("# Startup Digest")


def test_api_reports_generation_errors(tmp_path):
    def broken(store):
        raise GenerationError("no stories fetched")

    api = TestClient(create_app(EditionStore(str(tmp_path / "e.db")), broken))
    assert api.post("/editions/generate").status_code == 502


def test_same_event_merges_but_lookalike_story_does_not():
    arts = [Article(title=t, url=u, source_name=s, clean_text=x, published_at=NOW) for s, u, t, x in SAMPLES]
    unique, removed = dedupe_by_url(arts)
    sizes = sorted(len(c.articles) for c in cluster_articles(unique))
    assert (removed, sizes) == (1, [1, 2])
