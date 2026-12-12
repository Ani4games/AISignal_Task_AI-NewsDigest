"""HTML -> clean text.

News pages are full of non-article noise (menus, cookie banners, share buttons,
ads). We remove it structurally (by tag) and by class/id keyword, then collapse
whitespace.
"""
from __future__ import annotations

import re

from bs4 import BeautifulSoup

# Tags that never contain article prose.
_NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "aside",
               "form", "iframe", "svg", "button", "figure", "template"]

# If a class or id contains one of these words, treat the element as boilerplate.
_NOISE_KEYWORDS = re.compile(
    r"(nav|menu|sidebar|footer|header|banner|advert|ads?-|-ads?|^ads?$|promo|"
    r"newsletter|subscribe|cookie|share|social|related|comment|breadcrumb|popup|modal)",
    re.I,
)

_WS = re.compile(r"\s+")


def collapse_whitespace(text: str) -> str:
    return _WS.sub(" ", text).strip()


def _remove_noise(soup: BeautifulSoup) -> None:
    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    # Collect first, then decompose: mutating while iterating skips elements.
    noisy = []
    for el in soup.find_all(True):
        # Elements already detached by a parent's decompose() have attrs=None.
        if el.attrs is None:
            continue
        # Never remove the page's main containers: themes put layout classes such
        # as "has-sidebar" on <body>, which would otherwise wipe the whole article.
        if el.name in ("html", "body", "main", "article"):
            continue
        ident = " ".join(el.get("class", [])) + " " + (el.get("id") or "")
        if ident.strip() and _NOISE_KEYWORDS.search(ident):
            noisy.append(el)
    for el in noisy:
        if el.attrs is not None:
            el.decompose()


def html_to_text(html: str) -> str:
    """Strip tags/boilerplate from an HTML fragment or page; return plain text."""
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    _remove_noise(soup)
    # separator=" " stops words in adjacent tags from gluing together.
    return collapse_whitespace(soup.get_text(separator=" "))


def extract_article_text(html: str) -> str:
    """Extract the main body of a full article page.

    Prefer semantic containers (<article>, <main>); fall back to joining all
    paragraphs, which skips most leftover chrome even on messy pages.
    """
    if not html:
        return ""
    soup = BeautifulSoup(html, "html.parser")
    _remove_noise(soup)
    container = soup.find("article") or soup.find("main") or soup.body or soup
    paragraphs = [collapse_whitespace(p.get_text(" ")) for p in container.find_all("p")]
    paragraphs = [p for p in paragraphs if p]
    if paragraphs:
        return "\n\n".join(paragraphs)
    return collapse_whitespace(container.get_text(" "))
