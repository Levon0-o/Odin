# ODIN Search Discovery

`odin.research_search` defines a provider-neutral interface for finding
candidate public URLs in response to a research question.

## Current capability

- A provider implements `search(query, limit=...)` and returns
  `SearchResult` objects.
- ODIN validates and normalizes candidate HTTP(S) URLs.
- Duplicate URLs are removed, including common tracking parameters and
  fragments; provider order and metadata are retained.
- The result limit is bounded.
- Search snippets remain discovery hints. They are not evidence and do not
  count as inspected sources.

## Example adapter

```python
from odin.research_search import SearchResult, discover_sources


class MyPermittedSearchProvider:
    def search(self, query, *, limit=10):
        # Call a search API whose terms permit this use.
        # Convert its results into SearchResult objects.
        return [
            SearchResult(
                url="https://example.org/article",
                title="Example article",
                snippet="A short discovery hint",
                provider="my-search-api",
            )
        ][:limit]


candidates = discover_sources(
    "Do birds count as living dinosaurs?",
    MyPermittedSearchProvider(),
    limit=10,
)
```

## Important boundaries

- No search engine result pages are scraped by this module.
- No search API provider is bundled yet. A concrete adapter must follow that
  provider's API, terms, authentication, and rate limits.
- Discovery does not fetch or verify candidate pages. Use
  `odin.research_web.inspect_page(candidate.url)` for actual page inspection.
- A candidate only counts as inspected after page inspection succeeds.
- Do not bypass logins, paywalls, access controls, or site restrictions.
- Search results can be incomplete, duplicated, stale, or misleading. ODIN
  must compare inspected evidence and source provenance before drawing
  conclusions.
