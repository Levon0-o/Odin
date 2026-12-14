# ODIN Search Discovery

ODIN separates search-result discovery from page inspection and evidence
evaluation. Search results are candidate URLs, not verified evidence.

## Provider interface

A provider implements `search(query, limit=...)` and returns
`SearchResult` objects. `discover_sources` validates and normalizes public
HTTP(S) URLs, removes duplicates and common tracking parameters, and preserves
provider order and metadata.

## SearXNG provider

ODIN includes an adapter for a SearXNG instance that has its JSON output
format enabled. Configure an instance whose use is permitted by its operator.
No public instance is hardcoded, and no search service credentials are bundled.

```python
from odin.research_search import discover_sources
from odin.research_searxng import SearXNGProvider

provider = SearXNGProvider("https://your-permitted-searxng-instance.example")
candidates = discover_sources(
    "Do birds count as living dinosaurs?",
    provider,
    limit=10,
)
for candidate in candidates:
    print(candidate.title, candidate.url)
```

The adapter requests the instance's `/search` endpoint with
`format=json`, parses candidate URLs and metadata, and caps the response at
2 MiB. The instance must enable JSON output. Respect the instance operator's
terms, rate limits, and acceptable-use rules.

## Research pipeline status

1. **Discovery:** provider interface and configurable SearXNG JSON adapter.
2. **Inspection:** `odin.research_web.inspect_page(url)` fetches actual public
   page text and metadata.
3. **Evidence evaluation:** not yet automated. Snippets and titles must not be
   treated as proof; claims need inspected excerpts and provenance.
4. **Persistent research memory:** `odin.research_memory` stores sources,
   claims, and evidence links.

A discovered result counts as inspected only after page inspection succeeds.
ODIN does not bypass logins, paywalls, access controls, or site restrictions.
