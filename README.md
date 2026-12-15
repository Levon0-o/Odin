# ODIN

**ODIN — Autonomous System**

An independently developed language-model project. ODIN starts with randomly initialized weights and a custom decoder-only Transformer. PyTorch is the initial tensor, automatic-differentiation, and GPU-compute backend; the model architecture, tokenizer, training loop, evaluation, generation, and project logic are implemented in this repository.

## Project principles

1. **No pretrained intelligence:** all ODIN model weights begin from random initialization.
2. **No hosted model inference:** no Ollama, third-party model checkpoint, or AI API is used.
3. **Own the architecture:** model, tokenizer, training, evaluation, and inference logic live in this repository.
4. **Hybrid compute roadmap:** begin with PyTorch; progressively implement and validate selected tensor operations in our own C++/CUDA backend.
5. **Evidence over claims:** track validation metrics, tests, dataset provenance, and checkpoint metadata.
6. **Controlled autonomy:** future tools and computer access must use explicit permission boundaries.

## Current milestone: ODIN-0

- Byte-level UTF-8 tokenizer (256 token IDs).
- Custom byte-level BPE tokenizer trainer with no pretrained vocabulary.
- File-backed memory mapping for byte-token corpora and compact uint32 token buffers for BPE data, avoiding one Python integer object per token during model data loading.
- Optional chunked byte-BPE token-cache generation with source/tokenizer fingerprints and memory-mapped int32 loading, so repeated training runs do not need to re-tokenize the full corpus into RAM.
- A synthetic hardware benchmark that measures ODIN Transformer/AdamW throughput and peak CUDA memory across candidate micro-batches before selecting real training settings.
- A controlled learning-rate sweep that starts each candidate from the same random seed, holds the training setup fixed, and ranks checkpoints on the same independent BPB evaluation set.
- Decoder-only Transformer with rotary positional embeddings (RoPE), RMSNorm, SwiGLU feed-forward blocks, tied input/output embeddings, fused scaled-dot-product attention, and incremental KV-cached generation.
- Random parameter initialization with shared token embedding/output projection weights.
- Next-token training objective with AdamW, matrix-only weight decay, configurable gradient accumulation, gradient clipping, linear LR warmup and cosine decay.
- Optional CUDA FP16 mixed precision with gradient scaling; CPU runs automatically use full precision.
- Chronological train/validation split.
- Periodic train and validation loss measurement.
- Atomic checkpoints with optimizer state, RNG state, model configuration, and dataset/tokenizer fingerprints.
- Resumable training through `--resume`.
- JSON Lines experiment metrics, including learning rate, gradient norm, token throughput, tokens seen, mixed-precision mode and peak CUDA memory.
- Checkpoint-bound tokenizer metadata, so generation uses exactly the vocabulary used during training.
- Standalone held-out evaluation reporting cross-entropy, perplexity and bits per token.
- Initial native C++ CPU kernels for matrix multiplication and numerically stable row-wise softmax.
- Runtime personality loader and a prototype interactive chat CLI.
- Optional local SQLite conversation history, enabled only with `--save-history`; no automatic cloud sync.
- A corpus builder that records source paths, declared licences, hashes, deduplicates normalized documents, and requires explicit permitted-use confirmation.
- A corpus auditor that verifies source and output hashes, path containment, duplicate lineage, and exact corpus reconstruction; language-agnostic quality signals are reported separately as warnings.
- CI builds and loads the native library, checks native/PyTorch numerical parity, and smoke-tests tokenizer training, model training, checkpoint resume, text generation and held-out evaluation.

The included `data/train.txt` is a tiny smoke-test corpus. It verifies the pipeline only; it is not sufficient to produce a capable assistant. The chat interface is an integration scaffold, not evidence that the current randomly initialized/smoke-trained model can follow instructions.

### Training controls

The training configuration supports:
- `grad_accum_steps`: micro-batches per optimizer update; effective batch size is `batch_size × grad_accum_steps`.
- Training preflight prints the exact model parameter count, effective batch, token workload, equivalent train-token passes, and a labelled lower bound for persistent FP32 training-state memory. On CUDA it also reports currently free VRAM; it warns when the lower bound alone exceeds that amount. This is not a full peak-memory prediction because activations and temporary workspaces depend on the workload and hardware.
- `mixed_precision`: enable CUDA FP16 autocast and gradient scaling when a CUDA device is selected; CPU training remains full precision.
- Training-batch sampling uses a separate checkpointed RNG, so evaluation batches do not shift the next training window after resume. Older checkpoints retain their legacy global-RNG sampling path.
- `warmup_steps`: linear increase from zero to the base learning rate.
- `lr_decay_steps`: fixed step at which cosine decay reaches its minimum.
- `min_learning_rate`: lower bound after cosine decay.

The scheduler is stateless and derived from the saved global step and validated settings, so resumed runs continue the same learning-rate curve.

## Requirements

- Python 3.12 recommended
- PyTorch 2.2 or newer
- CMake 3.18+ and a C++17 compiler for the optional native backend
- Windows 10/11, Linux, or macOS

Install the PyTorch build suitable for your hardware from the [official PyTorch selector](https://pytorch.org/get-started/locally/).

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

### Build the custom C++ CPU backend (optional)

Install CMake and Visual Studio Build Tools with the C++ workload, then run:

```powershell
cmake -S native -B build/native
cmake --build build/native --config Release
$env:ODIN_NATIVE_LIBRARY = (Resolve-Path .\build\native\Release\odin_native.dll).Path
```

See `native/README.md` for Linux instructions and operation details. The current native backend is a correctness-first CPU reference, not a GPU accelerator and not yet integrated into autograd or Transformer training.

### First real pretraining run

A traceable Wikipedia starter-corpus downloader, attribution manifest, and
RTX 3050 first-pretraining preset are available in
[docs/FIRST_PRETRAINING.md](docs/FIRST_PRETRAINING.md). The downloader leaves
sources unapproved by default; review the CC BY-SA 4.0 terms and page notices
before explicitly approving any source for training.

### Prepare a training corpus

1. Put plain-text source files in `data/raw/`.
2. Copy `data/sources.example.json` to `data/sources.json`.
3. For each file, record its relative path, title, source, exact licence, and set `use_allowed` to `true` only after checking that the licence and terms permit your intended training use.
4. Build the corpus:

```powershell
python -m odin.corpus --root data/raw --manifest data/sources.json --output data/corpus.txt
```

ODIN normalizes Unicode and line endings, skips duplicate documents, writes `data/corpus.txt`, and creates a sidecar provenance manifest. It does not independently verify licences or grant permission. The raw source folder and generated corpus are excluded from Git by `.gitignore`.

Audit the generated corpus before tokenizer training or a long pretraining run:

```powershell
python -m odin.corpus_audit --corpus data/corpus.txt --root data/raw --source-manifest data/sources.json --report runs/corpus-audit.json
```

The auditor verifies that source files, corpus bytes, and provenance metadata still agree. It flags short documents, repeated lines, replacement characters, and unexpected control characters for manual review. Use `--fail-on-warnings` to make quality warnings block CI. See [docs/CORPUS_AUDIT.md](docs/CORPUS_AUDIT.md) for checks and limitations.

### Run tests

```powershell
python -m unittest discover -s tests -v
```

### Train ODIN's tokenizer from scratch

```powershell
python -m odin.tokenizer_train --input data/corpus.txt --vocab-size 320
```

This writes `artifacts/tokenizer.json`. BPE training only sees the training prefix; the held-out tail is excluded from tokenizer fitting. If this file is absent, ODIN uses the built-in byte tokenizer.

For larger BPE corpora, build a reusable disk-backed token cache:

```powershell
python -m odin.token_cache --data data/corpus.txt --tokenizer artifacts/tokenizer.json --output artifacts/corpus.tokens.i32 --chunk-bytes 8388608
```

Then use it during training:

```powershell
python -m odin.train --data data/corpus.txt --token-cache artifacts/corpus.tokens.i32 --tokenizer artifacts/tokenizer.json --steps 300
```

The cache is verified against the exact source bytes and tokenizer before training starts. The trainer memory-maps the compact int32 token stream. ByteTokenizer data already uses direct memory mapping and does not need a cache. See [docs/TOKEN_CACHE.md](docs/TOKEN_CACHE.md) for chunking, cache validation, and limitations.

### Benchmark the target hardware before choosing a micro-batch

Run a short synthetic benchmark using the model configuration and tokenizer intended for training:

```powershell
python -m odin.benchmark --model-config config/reasoning-model.json --tokenizer artifacts/reasoning-tokenizer.json --device cuda --batch-sizes 1,2,4 --steps 10 --warmup-steps 2 --grad-accum-steps 4 --mixed-precision --output runs/hardware-benchmark.json
```

The report compares tokens/second and peak CUDA memory. It does not save weights or replace the corpus-backed preflight. See [docs/HARDWARE_BENCHMARK.md](docs/HARDWARE_BENCHMARK.md) for interpreting the results.

### Compare learning rates on held-out data

Run matched training trials and rank the resulting checkpoints by bits-per-byte
on the same independent evaluation documents:

```powershell
python -m odin.lr_sweep --data data/corpus.txt --model-config config/first-pretraining-model.json --training-config config/first-pretraining-training.json --tokenizer artifacts/tokenizer.json --evaluation-manifest data/test-sources.json --evaluation-data-root data/raw-test/wikipedia --learning-rates 0.0001,0.0002,0.0003 --steps 200 --seed 42 --device cuda --context-mode bytes --byte-context 1024 --output-dir runs/lr-sweep
```

All trials use the same initialization seed and training settings; only the
learning rate and proportionally scaled minimum change. Each trial writes its
own checkpoint and metrics, and `report.json` records hashes and held-out
scores. Use a new output directory for each experiment. See
[docs/TRAINING_EXPERIMENTS.md](docs/TRAINING_EXPERIMENTS.md) for the comparison
contract and limitations.


### Check a training run before allocating the model

```powershell
python -m odin.train --data data/corpus.txt --dry-run
```

This validates the tokenizer and dataset, then reports the model size, effective batch, planned token workload, and minimum persistent training-state memory. It does not allocate model weights or create a checkpoint. A normal training run prints the same report automatically.

### Train ODIN from random initialization

```powershell
python -m odin.train --data data/corpus.txt --steps 300
```

### Instruction fine-tuning

ODIN accepts conversation data as JSON Lines when `--data-format instructions` is selected. Each line is one independent conversation record (one compact JSON object per line):

```json
{"id":"unique-example-id","source":"source title or URL","license":"exact licence and relevant terms","use_allowed":true,"messages":[{"role":"system","content":"Optional task-specific instruction."},{"role":"user","content":"The user request."},{"role":"assistant","content":"The expected assistant response."}]}
```

The optional system message must be first. Remaining messages must alternate user/assistant and end with an assistant response. Every record needs a unique ID, source, exact licence declaration and `use_allowed: true`; set that flag only after checking that training use is permitted. The validator records declarations but does not independently verify them. `data/instructions.example.jsonl` is a deliberately non-runnable template with `use_allowed: false`.

Instruction training uses the same `SYSTEM:`, `USER:` and `ASSISTANT:` message boundaries as ODIN chat. Prompt tokens are used as context but excluded from the loss; only assistant response tokens and the explicit `<|assistant_end|>` ending marker are supervised. Dataset splitting is deterministic by example ID, so a conversation cannot be split across train and validation. ODIN chat stops generation at that ending marker.

Run a preflight without allocating the model:

```powershell
python -m odin.train --data data/instructions.jsonl --data-format instructions --dry-run
```

For a two-stage run, first pretrain on permitted raw text:

```powershell
python -m odin.train --data data/corpus.txt --steps 300 --checkpoint checkpoints/odin-pretrain.pt
```

Then initialize instruction fine-tuning from that ODIN checkpoint. This loads only its model weights and starts a fresh optimizer; the model configuration and tokenizer must match:

```powershell
python -m odin.train --data data/instructions.jsonl --data-format instructions --init-from checkpoints/odin-pretrain.pt --steps 300 --checkpoint checkpoints/odin-instruct.pt
```

To fine-tune from random initialization instead, omit `--init-from`. Instruction fine-tuning is not a substitute for broad pretraining on a sufficiently large, diverse text corpus.

### Resume training

New checkpoints preserve the dedicated training-data sampler state as well as model, optimizer, scaler, and global RNG state. This reproduces the next sampled training window after resume for both text pretraining and instruction fine-tuning. See [docs/REPRODUCIBLE_SAMPLING.md](docs/REPRODUCIBLE_SAMPLING.md) for the reproducibility boundary.


```powershell
python -m odin.train --data data/corpus.txt --steps 600 --resume
```

Resume requires the same model configuration, tokenizer, training dataset contents and provenance manifest, batch size, gradient-accumulation settings, learning-rate schedule, weight decay, gradient clipping, validation split, and seed. The target `--steps` value is the total desired step count, not the number of additional steps. The LR decay horizon is fixed by `lr_decay_steps` in the training config, so extending a run does not silently change its schedule.

### Evaluate on a separate held-out text file

```powershell
python -m odin.evaluate --checkpoint checkpoints/odin-0.pt --data data/heldout.txt
```

The evaluator reports next-token cross-entropy, perplexity, and bits per token. The held-out text must not overlap with the training corpus; otherwise the score is not a valid generalization measurement.

### Generate text and chat

```powershell
python -m odin.generate --prompt "ODIN" --tokens 120
python -m odin.chat
```

Edit `personality/identity.md`, `personality/behavior.md`, or add `personality/instructions.md` to change the runtime system prompt. These files are inserted into the chat context; they do not update neural-network weights. Following those instructions reliably requires suitable pretraining and instruction fine-tuning, which ODIN has not completed yet.

### Save and resume local chat history (opt-in)

```powershell
python -m odin.chat --save-history
```

ODIN saves conversation messages to `data/odin_memory.sqlite3` on this device. History is not saved unless `--save-history` is supplied.

To list, inspect, resume, or delete saved conversations:

```powershell
python -m odin.memory list
python -m odin.memory show 1
python -m odin.chat --save-history --conversation-id 1
python -m odin.memory delete 1 --yes
```

Use `/clear` to start a new conversation. The old saved conversation remains in the database. Deletion requires the explicit `--yes` flag.

By default, checkpoints are stored at `checkpoints/odin-0.pt` and metrics are appended to `runs/odin-0/metrics.jsonl`. The checkpoint stores its tokenizer, so generation does not depend on a possibly changed local tokenizer file.

## Reasoning runtime (P1 foundation)

The P1 branch adds a structured plan contract, dependency validation, plan review, progress-state tracking, a local checkpoint adapter, and a held-out structural benchmark.

Validate a supplied plan or print the JSON Schema:

```powershell
python -m odin.reasoning --schema
python -m odin.reasoning --validate-plan path\to\plan.json
```

Ask a trained local ODIN checkpoint to propose a plan:

```powershell
python -m odin.reasoning_model --checkpoint checkpoints/odin-planner.pt --task "Investigate a technical issue" --device cuda --max-new-tokens 1024
```

Evaluate a checkpoint on the example planning benchmark:

```powershell
python -m odin.reasoning_eval --checkpoint checkpoints/odin-planner.pt --dataset data/reasoning_eval.example.jsonl --output runs/reasoning-eval.json --device cuda
```

The default model context is currently only 128 tokens, which is too small for the full plan prompt. A planner checkpoint needs a larger context window and actual instruction training on properly licensed plan examples. The random/smoke-trained model is not expected to produce valid plans. The benchmark reports structural metrics, not general intelligence or factual reasoning accuracy.

The plan progress runtime does not execute tools. Any future execution layer must separately enforce user permissions, approvals, input/output validation, and auditability.
## Reasoning training data (P1)

ODIN's reasoning dataset converter turns reviewed task/plan JSONL records into the existing assistant-only instruction format. It checks plan structure and task identity, rejects duplicate tasks, prevents exact task overlap with the held-out reasoning benchmark, and writes a SHA-256 provenance manifest:

```powershell
python -m odin.reasoning_data --input data/reasoning_train.jsonl --output data/reasoning_instructions.jsonl --evaluation data/reasoning_eval.example.jsonl
python -m odin.tokenizer_train --input data/reasoning_instructions.jsonl --vocab-size 512 --output artifacts/reasoning-tokenizer.json
```

Build the base checkpoint from a sufficiently large, diverse and properly licensed text corpus with the same model configuration and tokenizer, then instruction-tune it:

```powershell
python -m odin.train --data data/reasoning_instructions.jsonl --data-format instructions --model-config config/reasoning-model.json --training-config config/reasoning-training.json --tokenizer artifacts/reasoning-tokenizer.json --init-from checkpoints/reasoning-base.pt --steps 300 --checkpoint checkpoints/odin-planner.pt --metrics runs/reasoning-planner/metrics.jsonl
python -m odin.reasoning_eval --checkpoint checkpoints/odin-planner.pt --dataset data/reasoning_eval.example.jsonl --output runs/reasoning-eval.json --device cuda
```

The included reasoning configs are conservative starting values (2048-token context, small model, batch size 1), not hardware-verified recommendations. Run preflight and confirm available CUDA memory before full training. Short instruction conversations are right-padded with their padding masked out of the loss. Licence declarations are recorded, not independently verified; only include material whose terms permit model-training use. Synthetic CI fixtures test the pipeline and are not a capable training corpus.
## Evidence-grounded research synthesis (P2)

ODIN can now package the research engine's inspected claims into a bounded evidence brief. A future local checkpoint can draft a synthesis through an injected text generator, but the result is not accepted until every citation matches an inspected source, claim, and evidence stance from that exact report.

```powershell
# In Python, after obtaining a ResearchReport from ResearchEngine:
from odin.research_evidence import ResearchSynthesisEngine
from odin.reasoning_model import OdinCheckpointTextGenerator

generator = OdinCheckpointTextGenerator("checkpoints/odin-research.pt", device="cuda")
engine = ResearchSynthesisEngine(generator)
brief, synthesis = engine.synthesize(research_report)
print(synthesis.render_markdown(brief))
```

For a saved ResearchEngine report, the CLI writes JSON and Markdown outputs:

```powershell
python -m odin.research_synthesize --report runs/research.json --checkpoint checkpoints/odin-research.pt --output runs/synthesis.json --markdown-output runs/synthesis.md --device cuda
```

The brief defaults to 12 sources, 12 claims, 160 characters per excerpt and 1500 excerpt characters total. These limits can be adjusted with CLI arguments to fit the checkpoint's context window. Search snippets and failed inspections are excluded. Retrieved page text is treated as untrusted data, disputed claims must retain both sides of the evidence, and unknown or invented citation IDs are rejected. This validates citation provenance, not the truth of generated prose. The existing reasoning checkpoint is trained for plan generation, so a separate synthesis-trained checkpoint and evaluation set are required before relying on this capability.
## Research synthesis training (P2)

Reviewed report/synthesis pairs can be converted into ODIN's assistant-only instruction format. Each candidate must include a source and licence declaration plus explicit `use_allowed` and `privacy_reviewed` attestations. The converter validates the evidence brief and every source/claim/stance citation, rejects duplicate questions and held-out evaluation overlap, and writes a SHA-256 manifest.

```powershell
python -m odin.research_synthesis_data --input data/research_synthesis_train.jsonl --output data/research_synthesis_instructions.jsonl --evaluation data/research_synthesis_eval.example.jsonl
python -m odin.tokenizer_train --input data/research_synthesis_instructions.jsonl --vocab-size 512 --output artifacts/research-synthesis-tokenizer.json
python -m odin.train --data data/research_synthesis_instructions.jsonl --data-format instructions --model-config config/research-synthesis-model.json --training-config config/research-synthesis-training.json --tokenizer artifacts/research-synthesis-tokenizer.json --steps 2 --device cuda --dry-run
```

Only after a properly licensed base checkpoint with matching config/tokenizer exists should you replace the dry-run with a fine-tuning command using `--init-from`. The synthetic CI fixtures verify pipeline plumbing; they are not meaningful capability training data. The 4096-token config is a starting point, not a hardware-verified recommendation.
## Research synthesis evaluation

Evaluate a trained local synthesis checkpoint on the held-out report set:

```powershell
python -m odin.research_synthesis_eval --checkpoint checkpoints/odin-research.pt --dataset data/research_synthesis_eval.example.jsonl --output runs/research-synthesis-eval.json --device cuda
```

The benchmark measures valid synthesis rate, required-claim coverage, two-sided handling of disputed claims, and uncertainty compliance. It records checkpoint and dataset fingerprints. These metrics validate output structure and evidence-link behaviour, not factual accuracy or general reasoning quality.
## Architecture

```text
odin/
  core/model.py       RoPE Transformer, RMSNorm, SwiGLU, tied embeddings, fused SDPA, attention KV cache
  checkpoint.py       atomic save and safe checkpoint loading
  corpus.py            licensed-source corpus builder and provenance sidecar
  corpus_audit.py      corpus integrity verifier and quality-warning report
  token_cache.py       chunked BPE token-cache builder and mmap loader
  benchmark.py         synthetic hardware throughput and peak-memory benchmark
  data.py             compact token loading, dataset split and vectorized next-token batches
  evaluate.py          independent held-out evaluation
  memory.py            opt-in local SQLite conversation storage
  metrics.py           JSON Lines experiment logging
  tokenizer.py        byte tokenizer, custom byte-BPE trainer, compact encoding, serialization
  tokenizer_train.py  BPE tokenizer training command
  native_backend.py   ctypes bridge to our optional native C++ library
  personality.py      runtime personality loader and bounded prompt builder
  reasoning.py        structured plan contract, validation, review and progress state
  reasoning_model.py  local ODIN checkpoint adapter for plan generation
  reasoning_eval.py   held-out structural reasoning benchmark runner
  reasoning_data.py   validated task/plan to instruction-dataset converter
  research_evidence.py provenance-preserving evidence briefs and citation-checked synthesis
  research_synthesize.py local research synthesis CLI
  research_synthesis_data.py reviewed synthesis-to-instruction dataset converter
  research_synthesis_eval.py held-out synthesis evaluation runner
  train.py            training, evaluation, resume, checkpoint metadata
  generate.py         checkpoint-bound tokenizer and autoregressive generation
  chat.py             interactive prototype chat CLI
native/
  odin_native.cpp     native float32 matrix multiplication and row softmax
  CMakeLists.txt      C++17 shared-library build
config/
  model.json
  training.json
personality/
  identity.md
  behavior.md
tests/
  test_foundation.py
```

## Next milestones

1. Establish passing tests and meaningful baselines on a properly licensed text corpus.
2. Extend the data pipeline to large corpora and deterministic streaming/sharded batches.
3. Profile native kernels, add optimized operations, and investigate a CUDA implementation.
4. Integrate custom kernels through validated custom-autograd functions where worthwhile.
5. Pretrain on an adequate corpus, then instruction-tune; expand semantic memory and controlled tool use only after the language model foundation is reliable.

## Training data

Only use datasets whose provenance and licence permit the intended use. Keep dataset manifests and preprocessing scripts in version control; do not commit large datasets or private material.

## Runtime behaviour profiles

ODIN's chat runtime loads editable instructions from `personality/`. These files shape the prompt sent to the model; they do not alter model weights or grant the model tools or permissions.

The default profile is configured in `config/personality.json`. Available profiles are:

- `assistant` — general-purpose responses.
- `developer` — implementation, debugging, and testing focus.
- `operator` — task-oriented behaviour, initiative, and clear completion reports.

Override the configured default when launching chat:

```bash
python -m odin.chat --mode operator
python -m odin.chat --mode developer
python -m odin.chat --mode assistant
```

Edit `personality/identity.md` and `personality/behavior.md` for core rules. Edit the matching file under `personality/profiles/` to change a mode. Add `personality/instructions.md` for extra persistent instructions. The selected mode is placed first in the bounded system prompt so it has priority when context is limited.

**Important:** system instructions influence generation but do not guarantee instruction following. The model must first be pretrained and instruction-tuned, and the current chat runtime does not independently execute computer actions or call external tools.
