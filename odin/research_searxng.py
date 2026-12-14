"""SearXNG JSON API adapter for ODIN source discovery.

The instance URL is explicitly configured by the operator. This adapter uses
the documented JSON response format; it does not scrape HTML result pages.
"""
import json
import urllib.error
import urllib.parse
import urllib.request

from .research_search import SearchResult, _validate_limit, _validate_query
from .research_web import PageFetchError, _validate_public_url


class SearXNGError(RuntimeError):
    """The configured SearXNG instance could not return usable search results."""


class SearXNGProvider:
    """Search a configured SearXNG instance through its JSON API."""

    def __init__(self, base_url, *, timeout=15, user_agent="ODIN-ResearchBot/0.1"):
        safe_url = _validate_public_url(base_url)
        parsed = urllib.parse.urlsplit(safe_url)
        if parsed.query:
            raise ValueError("SearXNG base_url must not contain a query string.")
        if not isinstance(timeout, (int, float)) or isinstance(timeout, bool) or timeout <= 0:
            raise ValueError("timeout must be a positive number.")
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise ValueError("user_agent must be a non-empty string.")
        self.base_url = safe_url.rstrip("/")
        self.timeout = timeout
        self.user_agent = user_agent.strip()

    def search(self, query, *, limit=10):
        query = _validate_query(query)
        limit = _validate_limit(limit)
        endpoint = self.base_url + "/search"
        request_url = endpoint + "?" + urllib.parse.urlencode({
            "q": query,
            "format": "json",
        })
        request = urllib.request.Request(
            request_url,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "application/json",
            },
            method="GET",
        )
        try:
            opener = urllib.request.build_opener()
            with opener.open(request, timeout=self.timeout) as response:
                raw = response.read(2 * 1024 * 1024 + 1)
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise SearXNGError(f"SearXNG request failed: {error}") from error

        if len(raw) > 2 * 1024 * 1024:
            raise SearXNGError("SearXNG response exceeded the 2 MiB limit.")
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise SearXNGError("SearXNG returned invalid JSON.") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
            raise SearXNGError("SearXNG response does not contain a results list.")

        results = []
        for rank, item in enumerate(payload["results"], start=1):
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not isinstance(url, str) or not url.strip():
                continue
            engines = item.get("engines", [])
            provider = ", ".join(
                engine for engine in engines
                if isinstance(engine, str)
            ) if isinstance(engines, list) else ""
            results.append(SearchResult(
                url=url,
                title=item.get("title", "") if isinstance(item.get("title", ""), str) else "",
                snippet=item.get("content", "") if isinstance(item.get("content", ""), str) else "",
                provider=provider or "searxng",
                rank=rank,
            ))
            if len(results) >= limit:
                break
        return results
