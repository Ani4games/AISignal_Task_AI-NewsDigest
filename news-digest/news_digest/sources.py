"""The configured source list. Edit here to add/remove sources.

Two feeds (one RSS, one Atom) + one HTML page, as the spec requires. Feed URLs
are real public endpoints; if one changes, only this file needs updating.
"""
from news_digest.connectors import Connector, FeedConnector, HTMLListingConnector


def default_sources() -> list[Connector]:
    return [
        # RSS 2.0
        FeedConnector("TechCrunch Startups", "https://techcrunch.com/category/startups/feed/"),
        # Atom (The Verge publishes an Atom feed)
        FeedConnector("The Verge Tech", "https://www.theverge.com/rss/tech/index.xml"),
        # HTML page, no feed: selectors tuned to the page's card markup.
        HTMLListingConnector(
            "Crunchbase News", "https://news.crunchbase.com/",
            item_selector="article", link_selector="h2 a, h3 a",
            date_selector="time",
            # Crunchbase answers 403 for article pages, so we respect that and
            # use only the listing teaser.
            fetch_full_text=False,
        ),
    ]
