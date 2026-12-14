"""Provider-neutral discovery of candidate public sources for ODIN.

Search providers are explicit adapters. This module does not scrape search
result pages or assume that a search snippet is evidence. Every candidate URL
must still be inspected with research_web.inspect_page before it counts as a
reviewed source.
"""
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .research_web import _validate_public_url


_TRACKING_PARAMETERS = {
    "fbclid", "gclid", "dclid", "mc_cid", "mc_eid",
}


@dataclass(frozen=True)
class SearchResult:
    """A search provider's candidate URL and optional discovery metadata."""

    url: str
    title: str = ""
    snippet: str = ""
    provider: str = ""
    rank: int = 0


class SearchProvider(Protocol):
    """Adapter contract for a permitted search API or user-operated index."""

    def search(self, query: str, *, limit: int = 10) -> list[SearchResult]:
        """Return candidate results; snippets are discovery hints, not evidence."""
        ...


def _validate_query(query):
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string.")
    query = query.strip()
    if len(query) > 2000:
        raise ValueError("query cannot exceed 2000 characters.")
    return query


def _validate_limit(limit):
    if not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 100:
        raise ValueError("limit must be an integer between 1 and 100.")
    return limit


def normalize_result_url(url):
    """Validate a public HTTP(S) URL and remove fragments/common tracking IDs."""
    safe_url = _validate_public_url(url)
    parsed = urlsplit(safe_url)
    hostname = (parsed.hostname or "").lower()
    netloc = hostname
    if parsed.port and not (
        (parsed.scheme == "http" and parsed.port == 80)
        or (parsed.scheme == "https" and parsed.port == 443)
    ):
        netloc = f"{hostname}:{parsed.port}"
    query = urlencode([
        (key, value)
        for key, value in parse_qsl(parsed.query, keep_blank_values=True)
        if key.lower() not in _TRACKING_PARAMETERS
        and not key.lower().startswith("utm_")
    ])
    return urlunsplit((parsed.scheme.lower(), netloc, parsed.path or "/", query, ""))


def discover_sources(query, provider, *, limit=10):
    """Discover unique candidate URLs from an explicitly supplied provider.

    This function never treats snippets as verified facts and never fetches
    candidate pages. Call inspect_page for each returned URL to inspect content.
    """
    query = _validate_query(query)
    limit = _validate_limit(limit)
    if provider is None or not callable(getattr(provider, "search", None)):
        raise TypeError("provider must implement search(query, *, limit=...).")

    results = provider.search(query, limit=limit)
    if not isinstance(results, (list, tuple)):
        raise TypeError("provider.search must return a list or tuple of SearchResult objects.")

    discovered = []
    seen = set()
    for rank, result in enumerate(results, start=1):
        if not isinstance(result, SearchResult):
            raise TypeError("provider results must be SearchResult objects.")
        normalized_url = normalize_result_url(result.url)
        if normalized_url in seen:
            continue
        seen.add(normalized_url)
        discovered.append(SearchResult(
            url=normalized_url,
            title=result.title.strip() if isinstance(result.title, str) else "",
            snippet=result.snippet.strip() if isinstance(result.snippet, str) else "",
            provider=result.provider.strip() if isinstance(result.provider, str) else "",
            rank=result.rank if isinstance(result.rank, int) and result.rank > 0 else rank,
        ))
        if len(discovered) >= limit:
            break
    return discovered
