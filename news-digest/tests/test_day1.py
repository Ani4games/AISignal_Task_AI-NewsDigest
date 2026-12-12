"""Day 1 tests. All offline: saved fixtures stand in for HTTP responses."""
from pathlib import Path

import httpx

from news_digest.connectors import FeedConnector, HTMLListingConnector
from news_digest.dedup import cluster_articles, dedupe_by_url
from news_digest.models import Article
from news_digest.pipeline import ingest
from news_digest.text_utils import extract_article_text, html_to_text
from news_digest.url_utils import normalize_url

FIX = Path(__file__).parent / "fixtures"


def read(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


def rss() -> FeedConnector:
    return FeedConnector("TechCrunch", "https://techcrunch.com/feed/")


def atom() -> FeedConnector:
    return FeedConnector("The Verge", "https://www.theverge.com/feed")


def html() -> HTMLListingConnector:
    return HTMLListingConnector(
        "Crunchbase News", "https://news.crunchbase.com/",
        item_selector="article", link_selector="h2 a, h3 a",
    )


# ---------- URL normalization ----------
def test_normalize_strips_tracking_and_fragment():
    assert normalize_url("HTTPS://www.Example.com/a/b/?utm_source=x&id=7&fbclid=z#top") == \
        "https://example.com/a/b?id=7"


def test_normalize_sorts_params_and_handles_empty():
    assert normalize_url("https://x.com/p?b=2&a=1") == normalize_url("https://x.com/p?a=1&b=2")
    assert normalize_url("") == ""


# ---------- text cleaning ----------
def test_html_to_text_strips_noise():
    out = html_to_text('<div>Hi <b>there</b></div><script>evil()</script><div class="ad-slot">BUY</div>')
    assert out == "Hi there"


def test_extract_article_text_drops_chrome():
    text = extract_article_text(read("article_page.html"))
    assert "seed-stage startup" in text and "12 open roles" in text
    for junk in ("Menu", "Trending", "Share on X", "Subscribe"):
        assert junk not in text


# ---------- connectors ----------
def test_rss_parsing_and_missing_fields():
    arts = rss().parse(read("techcrunch_rss.xml"))
    assert len(arts) == 3  # the item with no link is skipped
    acme = arts[0]
    assert acme.url == "https://techcrunch.com/2026/12/08/acme-robotics-series-a"  # utm removed
    assert acme.published_at is not None and acme.published_at.tzinfo is not None
    assert "$20M" in acme.clean_text
    assert "Subscribe" not in acme.clean_text  # newsletter box stripped
    assert arts[2].published_at is None  # missing date handled, not fatal


def test_atom_parsing():
    arts = atom().parse(read("verge_atom.xml"))
    assert len(arts) == 3
    assert arts[0].url == "https://theverge.com/2026/12/8/acme-robotics-funding"  # ref= stripped
    assert arts[1].published_at is not None  # falls back to <updated>


def test_html_listing_parsing():
    arts = html().parse(read("crunchbase_listing.html"))
    assert len(arts) == 3  # linkless card skipped
    assert arts[0].url == "https://news.crunchbase.com/venture/acme-robotics-series-a"
    assert "BUY NOW" not in arts[0].clean_text
    assert arts[0].published_at.year == 2026
    assert arts[2].published_at is None  # unparseable date -> None


# ---------- dedup ----------
def test_url_dedup_keeps_richest():
    a = Article(title="T", url="https://x.com/a", source_name="s1", clean_text="short")
    b = Article(title="T", url="https://x.com/a", source_name="s2", clean_text="a much longer body")
    kept, removed = dedupe_by_url([a, b])
    assert removed == 1 and kept[0].clean_text == "a much longer body"


def _all_articles():
    return (rss().parse(read("techcrunch_rss.xml"))
            + atom().parse(read("verge_atom.xml"))
            + html().parse(read("crunchbase_listing.html")))


def _cluster_with(clusters, fragment):
    return next(c for c in clusters if any(fragment in a.url for a in c.articles))


def test_same_event_merges_across_sources():
    clusters = cluster_articles(dedupe_by_url(_all_articles())[0])
    acme = _cluster_with(clusters, "acme-robotics")
    assert len(acme.articles) == 3  # TechCrunch + Verge + Crunchbase
    assert {a.source_name for a in acme.articles} == {"TechCrunch", "The Verge", "Crunchbase News"}


def test_same_template_different_company_not_merged():
    # "Beta Health raises $20M Series A" shares template words with Acme but is a different event.
    clusters = cluster_articles(dedupe_by_url(_all_articles())[0])
    beta = _cluster_with(clusters, "beta-health")
    assert len(beta.articles) == 1


def test_leadership_move_merges_and_unrelated_stays_apart():
    clusters = cluster_articles(dedupe_by_url(_all_articles())[0])
    assert len(_cluster_with(clusters, "orbit").articles) == 2
    assert len(_cluster_with(clusters, "gadget-review").articles) == 1


# ---------- pipeline ----------
def test_ingest_stats_and_failed_source_isolated():
    class Boom(FeedConnector):
        def fetch_raw(self, client=None):
            raise httpx.ConnectError("down")

    # A mock transport serves fixtures so no real network is used.
    routes = {
        "https://techcrunch.com/feed/": read("techcrunch_rss.xml"),
        "https://www.theverge.com/feed": read("verge_atom.xml"),
        "https://news.crunchbase.com/": read("crunchbase_listing.html"),
    }
    client = httpx.Client(transport=httpx.MockTransport(
        lambda req: httpx.Response(200, text=routes[str(req.url)])))

    clusters, stats = ingest([rss(), atom(), html(), Boom("Broken", "https://broken.example")], client)
    assert stats.sources_failed == ["Broken"]
    assert stats.items_fetched == 9
    assert stats.clusters == len(clusters)
    assert stats.duplicates_merged == 9 - stats.url_duplicates_removed - len(clusters)
    assert stats.duplicates_merged >= 3
