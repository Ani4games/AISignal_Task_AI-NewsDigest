"""Day 2 tests. The LLM is faked, so no API key and no network are needed."""
import json
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from news_digest import grounding
from news_digest.day2 import load_env, process
from news_digest.extract import strict_schema
from news_digest.llm import LLMConfigError, LLMError, LLMResponse, OpenAICompatibleClient
from news_digest.models import Article, StoryCluster
from news_digest.schemas import Extraction, Section
from news_digest.text_utils import extract_article_text

NOW = datetime(2026, 12, 10, tzinfo=timezone.utc)
TEXT = (
    "Acme raised $20 million in a Series A round led by Sequoia Capital. "
    "Jane Doe, previously VP of Sales at Beta, joins Acme as chief executive officer."
)


def cluster(cid="c1", text=TEXT, hours_old=1, urls=("https://a.com/x",)):
    when = NOW - timedelta(hours=hours_old)
    arts = [Article(title="Acme raises $20M", url=u, published_at=when,
                    source_name="A", clean_text=text) for u in urls]
    return StoryCluster(cluster_id=cid, title="Acme raises $20M", articles=arts)


def answer(**kw):
    base = {"section": "fundraising", "confidence": 0.9, "company": "Acme",
            "amount": "$20M", "round": "Series A", "investors": ["Sequoia Capital"],
            "summary": "Acme raised $20M."}
    return json.dumps({**base, **kw})


class FakeLLM:
    """Returns the queued replies in order."""

    def __init__(self, *replies):
        self.replies = list(replies)

    def complete(self, messages, schema):
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return LLMResponse(reply, input_tokens=100, output_tokens=20)


def test_grounded_item_passes_and_urls_come_from_cluster():
    items, stats = process([cluster()], FakeLLM(answer()), now=NOW)
    assert items[0].needs_review is False, items[0].review_reasons
    assert items[0].source_urls == ["https://a.com/x"]
    assert (stats.llm_calls, stats.input_tokens, stats.items_published) == (1, 100, 1)


@pytest.mark.parametrize("bad", [
    {"company": "Globex"},
    {"amount": "$50M"},
    {"amount": "€20M"},
    {"amount": "$20B"},
    {"investors": ["Andreessen Horowitz"]},
    {"summary": "Acme raised $20M at a $300M valuation."},
    {"confidence": 0.3},
    {"summary": None},
])
def test_unsupported_claims_are_flagged(bad):
    items, _ = process([cluster()], FakeLLM(answer(**bad)), now=NOW)
    assert items[0].needs_review and items[0].review_reasons


def test_name_match_is_whole_word():
    assert not grounding.mentions("Ann", grounding.normalize("Acme announced a round"))


def test_role_aliases_are_accepted():
    ex = Extraction(section=Section.TALENT, confidence=0.9, person="Jane Doe",
                    previous_role="Vice President of Sales", new_role="CEO", summary="Jane Doe joins Acme.")
    assert grounding.check(ex, TEXT, ["https://a.com/x"]) == []


def test_invented_apply_url_is_replaced():
    reply = answer(section="startups_hiring", notable_roles=["chief executive officer"],
                   apply_or_source_url="https://evil.example/apply", round=None)
    items, _ = process([cluster()], FakeLLM(reply), now=NOW)
    assert items[0].fields["apply_or_source_url"] == "https://a.com/x"
    assert items[0].needs_review


def test_irrelevant_is_dropped():
    items, stats = process([cluster()], FakeLLM(answer(section="irrelevant")), now=NOW)
    assert items == [] and stats.irrelevant_dropped == 1


def test_invalid_json_is_retried_once():
    items, stats = process([cluster()], FakeLLM("not json", answer()), now=NOW)
    assert len(items) == 1 and stats.llm_calls == 2


def test_failed_story_does_not_stop_the_run():
    fake = FakeLLM(LLMError("boom"), answer())
    items, stats = process([cluster("c1"), cluster("c2")], fake, now=NOW)
    assert len(items) == 1 and stats.llm_failures == 1


def test_ranking_prefers_fresh_multi_source_and_limits_calls():
    old = cluster("old", hours_old=200)
    fresh = cluster("fresh", hours_old=1, urls=("https://a.com/1", "https://b.com/1"))
    items, _ = process([old, fresh], FakeLLM(answer(), answer()), now=NOW)
    assert [i.cluster_id for i in items] == ["fresh", "old"]
    _, stats = process([old, fresh], FakeLLM(answer()), max_clusters=1, now=NOW)
    assert stats.clusters_skipped_over_limit == 1


def test_strict_schema_shape():
    schema = strict_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(Extraction.model_fields)


def _client(*responses):
    queue = list(responses)
    transport = httpx.MockTransport(lambda request: queue.pop(0))
    return OpenAICompatibleClient("https://x.test/v1", "k", "m",
                                  client=httpx.Client(transport=transport), sleep=lambda s: None)


def test_client_retries_rate_limit_and_reads_usage():
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "{}"}}],
                                   "usage": {"prompt_tokens": 7, "completion_tokens": 3}})
    result = _client(httpx.Response(429, headers={"retry-after": "1"}), ok).complete([], {})
    assert (result.input_tokens, result.output_tokens) == (7, 3)


def test_client_stops_on_bad_key():
    with pytest.raises(LLMConfigError):
        _client(httpx.Response(401, text="bad key")).complete([], {})


def test_env_file_ignores_inline_comments_and_blanks(tmp_path, monkeypatch):
    monkeypatch.delenv("T_A", raising=False)
    monkeypatch.delenv("T_B", raising=False)
    (tmp_path / ".env").write_text("T_A=groq   # note\nT_B=   # blank\n")
    load_env(str(tmp_path / ".env"))
    import os
    assert os.environ.pop("T_A") == "groq" and "T_B" not in os.environ


def test_body_layout_class_does_not_wipe_article():
    html = '<body class="single has-sidebar"><article><p>Acme raised money.</p></article></body>'
    assert extract_article_text(html) == "Acme raised money."
