"""Offline dedup demo on made-up sample articles (all companies are fictional).

Live feeds do not always overlap on a given day; this shows the logic reliably.
Run: python -m news_digest.demo_dedup
"""
from datetime import datetime, timezone

from news_digest.dedup import cluster_articles, dedupe_by_url
from news_digest.models import Article
from news_digest.url_utils import normalize_url

WHEN = datetime(2026, 12, 9, tzinfo=timezone.utc)

# (outlet, url, title, text)
SAMPLES = [
    ("Outlet A", "https://a.example/zorvex?utm_source=x", "Zorvex raises $20M Series A for warehouse robots",
     "Zorvex raised $20 million in a Series A round to build warehouse robots."),
    ("Outlet A", "https://a.example/zorvex", "Zorvex raises $20M Series A for warehouse robots",
     "Zorvex raised $20 million in a Series A round to build warehouse robots."),
    ("Outlet B", "https://b.example/robots", "Warehouse robots startup Zorvex raises $20 million Series A",
     "Zorvex, which builds warehouse robots, raised $20 million in a Series A round."),
    ("Outlet C", "https://c.example/quillon", "Quillon raises $20M Series A for legal software",
     "Quillon raised $20 million in a Series A round to build legal software."),
]


def main() -> None:
    articles = [
        Article(title=t, url=normalize_url(u), published_at=WHEN, source_name=s, clean_text=x)
        for s, u, t, x in SAMPLES
    ]
    print(f"{len(articles)} articles in")
    print(f"normalize_url({SAMPLES[0][1]}) -> {normalize_url(articles[0].url)}")
    unique, removed = dedupe_by_url(articles)
    print(f"level 1 (same URL): removed {removed}")
    for cluster in cluster_articles(unique):
        print(f"level 2 story: {cluster.title}")
        for url in cluster.source_urls:
            print(f"    {url}")


if __name__ == "__main__":
    main()
