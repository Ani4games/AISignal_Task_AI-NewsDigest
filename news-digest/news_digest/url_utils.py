"""URL normalization.

Goal: two links to the same article must normalize to the SAME string, so we can
dedupe exact repeats cheaply before doing any fuzzy similarity work.
"""
from __future__ import annotations

from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Query params that only track marketing/referral and never change the page.
_TRACKING_PARAMS = {
    "fbclid", "gclid", "dclid", "msclkid", "mc_cid", "mc_eid", "igshid",
    "ref", "ref_src", "ref_url", "source", "cmpid", "ncid", "_hsenc", "_hsmi",
    "yclid", "spm",
}


def _is_tracking(key: str) -> bool:
    k = key.lower()
    return k.startswith("utm_") or k in _TRACKING_PARAMS


def normalize_url(url: str) -> str:
    """Return a canonical form of `url`.

    Steps (each one exists to merge a real-world duplicate pattern):
      - lowercase scheme + host (they are case-insensitive)
      - drop the #fragment (client-side only)
      - strip tracking params, sort the rest (param order is irrelevant)
      - drop default ports and a leading "www."
      - strip a trailing slash on non-root paths
    """
    url = (url or "").strip()
    if not url:
        return ""
    parts = urlsplit(url)
    scheme = (parts.scheme or "https").lower()
    host = (parts.hostname or "").lower()
    if host.startswith("www."):
        host = host[4:]
    # Keep a non-default port; drop :80 / :443.
    port = parts.port
    if port and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        host = f"{host}:{port}"

    query = urlencode(
        sorted((k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if not _is_tracking(k))
    )
    path = parts.path or "/"
    if len(path) > 1 and path.endswith("/"):
        path = path.rstrip("/")
    return urlunsplit((scheme, host, path, query, ""))
