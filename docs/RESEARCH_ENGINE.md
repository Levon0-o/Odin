# ODIN Autonomous Research Engine (P0)

This document describes the end-to-end research pipeline introduced on the
training-foundation branch. The pipeline uses the existing discovery, page
inspection, and research-memory modules. It does **not** call the neural model
and does **not** write training data.

## What it does

1. **Adaptive plan** — chooses shallow / standard / deep depth from the question
   text (or an explicit `--depth` override).
2. **Discovery** — asks a configured search provider (SearXNG JSON) for candidate
   URLs. Snippets are discovery hints only; they are never treated as evidence.
3. **Access control** — always checks robots.txt (SSRF-safe fetch) and applies a
   per-host minimum delay before each request. There is no ignore-robots switch.
4. **Inspection** — fetches and parses public pages via `research_web.inspect_page`.
5. **Claim extraction** — deterministic sentence selection and lexical linking of
   supporting / contradicting / mentioning evidence. Uncertain claims stay
   `unverified`.
6. **Independence & contradictions** — when a full content hash is available,
   identical page text shares one lineage even across hosts, so mirrored or
   syndicated copies are not counted as independent corroboration.
7. **Structured report** — JSON object with plan, sources, claims, contradictions,
   synthesis, confidence rationale, limitations, and a full action log.
8. **Optional memory** — when requested, sources and claims are stored in
   `ResearchMemory` with `training_use_allowed=false` and claims left
   `unverified` until explicit review.

## CLI

```bash
# Adaptive plan only (no network)
python -m odin.research "Do birds count as living dinosaurs?" --searxng https://example.invalid --plan-only

# Full run against a permitted SearXNG instance
python -m odin.research "Do birds count as living dinosaurs?" \
  --searxng https://your-permitted-searxng.example \
  --depth standard \
  --max-inspect 8 \
  --min-delay 1.0 \
  --output report.json

# Optionally persist to local research memory
python -m odin.research "..." --searxng https://... --persist-memory --memory-db data/odin_research.sqlite3
```

## Python API

```python
from odin.research_engine import ResearchEngine, plan_research
from odin.research_searxng import SearXNGProvider
from odin.research_rate import ResearchAccessController

provider = SearXNGProvider("https://your-permitted-searxng.example")
access = ResearchAccessController(min_delay_seconds=1.0)
engine = ResearchEngine(provider, access=access)
report = engine.run("Do birds count as living dinosaurs?", persist_memory=False)
print(report.synthesis)
print(report.to_json())
```

## Safety boundaries

- Read-only public HTTP(S) only (enforced by `research_web`).
- robots.txt is always consulted via the same public-URL protections as page inspection; disallowed paths are skipped and logged.
- Per-host rate limiting is always applied.
- No login, form submission, paywall bypass, or JavaScript execution.
- Search snippets never enter claim text or evidence excerpts.
- Memory persistence is opt-in; training reuse remains opt-in and default-false.
- The action log records every plan, discover, access_check, inspect, extract,
  persist, and report step for auditability.

## Files

| Path | Role |
|------|------|
| `odin/research_engine.py` | Planner, claim extraction, orchestrator, report |
| `odin/research_rate.py` | Per-host rate limiter + robots.txt checker |
| `odin/research.py` | CLI entry point |
| `tests/test_research_engine.py` | Offline unit/pipeline tests |
| `docs/RESEARCH_ENGINE.md` | This document |

## Limitations (current)

- Claim extraction is heuristic (sentence + lexical overlap). It does not
  perform full coreference, citation-graph analysis, or expert source ranking.
- Lineage uses full content hashes when available; citation-graph syndication
  detection remains future work.
- No automatic primary-vs-secondary classification.
- No scheduled re-checking yet (memory already supports `review_after` / expire).
- Evaluation of report quality is manual; no research regression suite yet.
- The language model is not involved; synthesis text is template-based.
