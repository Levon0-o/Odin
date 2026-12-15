# ODIN bits-per-byte evaluation

ODIN's standard evaluator reports bits per token. This tool adds bits-per-byte (BPB) evaluation for byte and byte-BPE checkpoints, including multi-document datasets and reproducible JSON reports.

## Context modes

- `tokens`: each input window contains at most the checkpoint's configured context length in tokens.
- `bytes`: each input window contains at most the configured raw-byte budget and at most the checkpoint's context length in tokens.

Both modes reset context between windows and between documents. Every adjacent-token prediction is scored exactly once. The first token in each document is context only, so its bytes are excluded from the BPB denominator.

BPB is calculated as:

`total next-token negative log-likelihood / (ln(2) * predicted UTF-8 bytes)`

For byte-BPE tokenizers, token byte lengths are derived from the checkpoint's tokenizer vocabulary. The evaluator verifies that token byte lengths cover the complete source document.

## Evaluate a manifest-backed dataset

Manifest records must be in a `sources` list and contain relative `path` fields. Optional `sha256` and `bytes` fields are verified. Paths are resolved below `--data-root`; absolute paths and path traversal are rejected.

Example using the independent Wikipedia test manifest:

```powershell
.\.venv\Scripts\python.exe -m odin.evaluate_bpb `
    --checkpoint checkpoints/odin-first-pretrain.pt `
    --checkpoint checkpoints/odin-bpe-clean-768-equal-updates.pt `
    --manifest data/test-sources.json `
    --data-root data/raw-test/wikipedia `
    --context-mode bytes `
    --byte-context 1024 `
    --device cuda `
    --output runs/odin-independent-bpb.json
```

The first checkpoint is the comparison baseline. Later checkpoints include percentage difference versus that first result.

Use `--context-mode tokens` to compare at equal token context. Repeat `--data path/to/file.txt` to evaluate a set of individual UTF-8 files without a manifest.

The report includes checkpoint hashes, dataset manifest hash (when supplied), document hashes, tokenizer information, context settings, per-document metrics, aggregate BPB and comparison percentages. Existing report files are not overwritten unless `--overwrite` is supplied.

## Tests

Run the focused tests:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p 'test_evaluate_bpb.py' -v
```

Run the complete test suite:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
