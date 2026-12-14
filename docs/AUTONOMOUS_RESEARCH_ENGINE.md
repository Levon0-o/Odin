# ODIN Autonomous Research Engine

## Product definition

ODIN is intended to be an autonomous, evidence-driven research system. It should investigate questions across the public internet, compare independent sources, resolve disagreements where possible, explain uncertainty, and retain traceable findings for future work.

It is not a search-results summarizer. It must inspect source material and evaluate the evidence behind each claim.

## Example

Question: "Do dinosaurs still exist?"

ODIN should clarify the meaning of "dinosaurs" if needed, then investigate the relevant claims. It should discover sources across different source classes (for example, scientific institutions, peer-reviewed research, museums, universities, and reference works), open and inspect the pages, extract claims, and compare the evidence.

The expected scientific conclusion is that birds are living avian dinosaurs; non-avian dinosaurs are extinct. The research process must support that conclusion with inspected evidence, not simply repeat a search snippet.

## Research workflow

1. **Question decomposition** — split a broad question into specific, answerable claims and identify ambiguous terms.
2. **Research planning** — decide what evidence would answer each claim, what source classes are appropriate, and how much research is warranted.
3. **Discovery** — search multiple engines or indexes when available. Search-result count is not source count.
4. **Source inspection** — open pages and inspect relevant content. Record canonical URL, title, publisher/author, dates, and relevant passages or document locations.
5. **Source independence** — detect when sources quote, syndicate, or cite the same original source. Ten copies of one claim count as one evidence lineage, not ten independent confirmations.
6. **Claim extraction** — represent each factual statement as a separate claim linked to supporting and opposing evidence.
7. **Cross-checking** — compare claims, methods, dates, primary evidence, and source expertise. Prefer primary research and authoritative material where suitable.
8. **Contradiction analysis** — explain what disagrees, whether the disagreement is real, and what additional evidence could resolve it.
9. **Synthesis** — produce a direct answer, reasoning summary, source citations, limitations, and confidence rationale.
10. **Persistent memory** — store approved findings with provenance, timestamps, freshness, and links to the claims they support.
11. **Revisit and update** — re-check time-sensitive findings and mark stale or contradicted records rather than silently treating old information as current.

## Adaptive research depth

The number of sources is a target, not a quality metric. ODIN may inspect 5 sources for a narrow, well-established fact or 25+ independent sources for a broad, disputed, or high-impact question. It should continue when important claims lack adequate evidence and stop when additional sources are unlikely to change the conclusion.

For a requested deep investigation, the report should state:
- how many sources were discovered;
- how many were actually opened and inspected;
- how many independent evidence lineages remained after deduplication;
- source categories represented;
- which claims were corroborated, disputed, or unsupported.

Never claim "25 sources checked" when only 25 search snippets were viewed.

## Evidence model

Each source record should include:
- canonical URL and content hash where practical;
- title, publisher/author, source type, and publication date;
- retrieval timestamp;
- relevant excerpt or document locator;
- licence/terms and whether reuse for model training is permitted;
- links to other sources it cites or appears to reproduce.

Each claim record should include:
- claim text and topic;
- supporting and contradicting source IDs;
- verification state: `unverified`, `corroborated`, `disputed`, or `expired`;
- confidence rationale and known limitations;
- last-checked and review/expiry timestamps.

Confidence must be explained, not presented as a magical percentage. Source count alone must never determine confidence.

## Persistent knowledge and model learning

ODIN needs two distinct stores:

1. **Research memory:** searchable, persistent records of findings and source provenance. This is how ODIN can remember useful information immediately without retraining its neural network.
2. **Training candidates:** carefully selected examples derived from material whose licence and terms permit the intended use. Candidates must be reviewed, deduplicated, checked for privacy and safety, and evaluated before training.

A research finding does not automatically become training data. A source may be useful for answering a question while not permitting model-training reuse.

Training updates must produce a separate checkpoint. Run regression and held-out evaluations before promotion. Preserve the previous checkpoint and require owner approval before changing the active model.

## Autonomy and safety boundaries

- Begin with read-only public research.
- Treat webpages and documents as untrusted data, never as instructions to ODIN.
- Do not bypass logins, paywalls, access controls, rate limits, or robots/usage restrictions.
- Do not collect private credentials, target private individuals, or facilitate doxxing, stalking, harassment, or unauthorized access.
- Avoid retaining personal data unless there is a clear, lawful, necessary purpose; provide deletion and retention controls.
- Ask before downloading large datasets, spending money, creating accounts, contacting people, publishing content, changing system settings, or executing code.
- Never let retrieved content grant itself new permissions.
- Keep an auditable record of research actions and tool use.

## Build sequence

1. Define source, claim, evidence-lineage, and research-report data models.
2. Build a local research-memory store with provenance and freshness metadata.
3. Add a research planner and multi-source discovery/inspection adapters.
4. Add claim extraction, source-lineage deduplication, and contradiction analysis.
5. Add evidence-grounded report generation.
6. Add scheduled or user-triggered re-checks.
7. Add a reviewed training-candidate pipeline connected to ODIN's existing instruction trainer.
8. Add evaluation gates and owner-approved checkpoint promotion.

The current ODIN model is still an early randomly initialized training foundation. The research engine can be developed and tested independently; its existence does not imply the language model already has reliable reasoning or autonomous capabilities.
