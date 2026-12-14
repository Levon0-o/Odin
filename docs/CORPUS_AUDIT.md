# ODIN corpus audit (P3)

The corpus builder creates a UTF-8 training file and a sidecar provenance manifest. The audit command verifies that this generated artifact still matches the source files and metadata that produced it.

## Run an audit

After building a corpus:

```powershell
python -m odin.corpus_audit --corpus data/corpus.txt --root data/raw --source-manifest data/sources.json --report runs/corpus-audit.json
```

The provenance sidecar defaults to `data/corpus.txt.manifest.json`. Supply `--provenance` when it is stored elsewhere. The original source manifest is optional, but passing `--source-manifest` verifies that it has not changed since corpus construction.

A successful audit checks:

- The corpus file SHA-256 and byte count against its sidecar.
- Every unique source file's normalized SHA-256, byte count, and character count.
- Source paths remain inside the declared source root, including after resolving symlinks.
- Duplicate records still match their declared canonical source.
- Reconstructing the corpus from the current source files, in manifest order, produces the exact corpus bytes.
- The original source manifest SHA-256, when supplied.

## Quality warnings

The audit also flags documents below `--min-document-characters` (default 200), unusually repetitive non-empty lines, Unicode replacement characters, and unexpected control characters. These are language-agnostic review signals; they do not prove that a document is low quality or unsuitable.

Use `--fail-on-warnings` in CI or before an expensive run when any flagged document should block the workflow. Thresholds can be adjusted with `--min-document-characters` and `--max-repeated-line-fraction` (default 0.5).

The JSON report includes integrity errors, quality warnings, per-document metrics, corpus fingerprints, and explicit limitations. An integrity mismatch returns a non-zero process exit code. Warnings return success unless `--fail-on-warnings` is set.

## What this cannot prove

The auditor verifies consistency with files and declarations you provide. It cannot independently establish copyright ownership, licence validity, contractual permission, factual accuracy, usefulness, language balance, semantic deduplication, or train/evaluation separation. Review source terms and dataset content manually. A clean audit is not evidence that the corpus is large enough to train a capable model.
