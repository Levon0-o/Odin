# ODIN sharded training data (P4)

Large corpora should not require one contiguous Python tensor in host memory. P4 adds a token-shard build path and a trainer loader that memory-maps shard files and copies only sampled batches to the selected device.

## Build token shards

First build a corpus with its provenance sidecar and train the tokenizer using only permitted source material:

```powershell
python -m odin.corpus --root data/raw --manifest data/sources.json --output data/corpus.txt
python -m odin.tokenizer_train --provenance data/corpus.txt.manifest.json --root data/raw --vocab-size 320 --output artifacts/tokenizer.json
```

Then create token shards:

```powershell
python -m odin.shards --provenance data/corpus.txt.manifest.json --root data/raw --tokenizer artifacts/tokenizer.json --output-dir data/token-shards --context-length 2048 --max-shard-tokens 1000000 --validation-fraction 0.1
```

The shard builder re-hashes each normalized source file against the corpus provenance sidecar before encoding it. It selects the final documents in manifest order for validation, keeping source documents wholly on one side of the split. It writes compact binary token IDs and a `manifest.json` containing each shard's token count, byte count and SHA-256, tokenizer fingerprint, source fingerprints, split metadata and storage dtype.

Each document is tokenized independently, with a newline separator inserted between documents. This deliberately prevents BPE merges from crossing source-document boundaries. Token IDs are stored as uint8 for the byte tokenizer or int32 for byte-BPE.

When using BPE, the provenance-aware tokenizer command applies the same document-level split and fits merges only on the training-side documents. The shard builder verifies the tokenizer's provenance fingerprint and checks that every recorded tokenizer-training document belongs to the training split. It rejects generic BPE tokenizers whose training split cannot be established. The tokenizer fit is capped at 1,000,000 bytes by default (`--max-training-bytes`) to bound the current Python BPE trainer's memory and runtime; this sample is for learning merge rules, not the language model's full pretraining corpus.

## Train from shards

Use the shard manifest as `--data` and select `--data-format shards`:

```powershell
python -m odin.train --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --steps 300 --checkpoint checkpoints/odin-pretrain.pt --metrics runs/odin-pretrain/metrics.jsonl
```

Run a preflight first:

```powershell
python -m odin.train --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --steps 300 --dry-run
```

The loader verifies every shard path, byte size, SHA-256 and tokenizer fingerprint before memory-mapping the files. Each training batch samples uniformly from all valid next-token windows across the selected split. A window is always contained in one shard; samples never silently cross file boundaries. Only batch tensors are copied to the model device.

The training loop uses PyTorch's global random-number generator for shard selection and window positions. ODIN checkpoints already save and restore CPU and CUDA RNG state, so a resumed run continues the deterministic sampling sequence, subject to the same hardware/software determinism limits as the underlying model kernels. Keep the shard manifest, shard files, tokenizer and training settings unchanged when resuming.

## Data split and caveats

Validation is split by source document, using the final documents in the corpus builder's manifest order until the requested byte fraction is met. The actual token fraction can differ because documents tokenize to different lengths. At least two unique source documents are required. The train and validation files are independently sharded and are never mixed by the sampler.

This prevents exact source-document leakage, but it does not detect semantic overlap between separately published copies or paraphrases. It does not validate licence declarations or source quality. Run the P3 corpus audit before sharding and review the source terms manually.

The shard builder must be run with a context length no larger than the context length supported by every shard. Its `--context-length` controls the minimum shard size; the model context can be smaller at training time, but the trainer rejects a shard that cannot provide at least one full window.

Sharded loading bounds host-memory use for token storage, not total training memory. The model, optimizer, sampled batches, evaluation buffers and CUDA activations still consume memory. Use the training preflight and real hardware measurements before long runs.
