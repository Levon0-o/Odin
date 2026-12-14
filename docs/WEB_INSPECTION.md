# ODIN Public Web Inspection

`odin.research_web.inspect_page(url)` fetches one public HTTP(S) page and extracts readable text, title, description, author, publication date, canonical URL, links, and a SHA-256 content hash.

## Example

```python
from odin.research_web import inspect_page

page = inspect_page("https://example.org/research")
print(page["title"])
print(page["text"])
print(page["canonical_url"])
```

## Boundaries

- Read-only GET requests; no browser JavaScript execution, form submission, login, or authentication.
- Only HTTP(S) URLs and globally routable destinations are accepted; redirects are checked too.
- Responses are limited to 2 MiB by default (maximum configurable limit: 10 MiB).
- Only HTML, XHTML, and plain text are accepted.
- Fetching is not the same as source verification. ODIN must still evaluate authorship, evidence, independence, date, and reliability.
- Search discovery, robots/terms policy integration, rate limiting, and a persistent audit log are separate components still to be implemented. Do not treat this page reader as permission to crawl a site.
