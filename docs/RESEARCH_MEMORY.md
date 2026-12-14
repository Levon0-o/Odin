# ODIN Research Memory

ODIN's research memory is separate from its conversation history and neural-network weights. It stores source provenance, claims, and supporting or contradicting evidence in a local SQLite database.

## Quick start

Create/use the local research database and search claims:

```powershell
python -m odin.research_memory search "dinosaurs"
```

Show one claim and all linked evidence:

```powershell
python -m odin.research_memory show CLAIM_ID
```

Mark records whose review date has passed as expired:

```powershell
python -m odin.research_memory expire-due
```

The Python API is available through `ResearchMemory` in `odin.research_memory`. It supports adding inspected sources, adding atomic claims, linking supporting/contradicting/mentioning evidence, searching claims, and reviewing stored evidence.

## Important distinctions

- Storing a source does not mean ODIN endorses it.
- A claim starts as `unverified`; verification must be an explicit review step.
- Evidence lineage is supplied by the research layer. Multiple copied pages should share one lineage key so they do not count as independent corroboration.
- `training_use_allowed` defaults to false. Research memory is not automatically training data.
- The module stores metadata and excerpts; it does not fetch webpages or independently verify licences.
- The database is local by default at `data/odin_research.sqlite3`.
