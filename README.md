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
- A token-shard builder and memory-mapped sampler for large pretraining corpora, with document-level train/validation separation and hash-verified shard manifests.
- CI builds and loads the native library, checks native/PyTorch numerical parity, and smoke-tests tokenizer training, model training, checkpoint resume, text generation and held-out evaluation.

The included `data/train.txt` is a tiny smoke-test corpus. It verifies the pipeline only; it is not sufficient to produce a capable assistant. The chat interface is an integration scaffold, not evidence that the current randomly initialized/smoke-trained model can follow instructions.

### Training controls

The training configuration supports:
- `grad_accum_steps`: micro-batches per optimizer update; effective batch size is `batch_size × grad_accum_steps`.
- Training preflight prints the exact model parameter count, effective batch, token workload, equivalent train-token passes, and a labelled lower bound for persistent FP32 training-state memory. On CUDA it also reports currently free VRAM; it warns when the lower bound alone exceeds that amount. This is not a full peak-memory prediction because activations and temporary workspaces depend on the workload and hardware.
- `mixed_precision`: enable CUDA FP16 autocast and gradient scaling when a CUDA device is selected; CPU training remains full precision.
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

### Prepare sharded training data (P4)

For larger corpora, train the tokenizer and build document-level token shards:

```powershell
python -m odin.tokenizer_train --provenance data/corpus.txt.manifest.json --root data/raw --vocab-size 320 --output artifacts/tokenizer.json
python -m odin.shards --provenance data/corpus.txt.manifest.json --root data/raw --tokenizer artifacts/tokenizer.json --output-dir data/token-shards --context-length 2048 --max-shard-tokens 1000000
```

Train using the generated manifest, after running preflight:

```powershell
python -m odin.train --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --steps 300 --dry-run
python -m odin.train --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --steps 300 --checkpoint checkpoints/odin-pretrain.pt
```

The loader hash-verifies and memory-maps token shards, then copies only sampled batches to the selected device. Validation is held out by source document. The sampler uses ODIN's checkpointed PyTorch RNG state for deterministic continuation when the same shard manifest, tokenizer and training settings are reused. See [docs/SHARDED_TRAINING.md](docs/SHARDED_TRAINING.md) for details and limitations.

### Profile training throughput and GPU memory (P5)

Before a long run, measure the actual model, dataset and micro-batch on the target machine:

```powershell
python -m odin.profile --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --device cuda --warmup-steps 3 --measure-steps 10 --output runs/rtx-profile.json
```

The profiler reports GPU/CPU information, VRAM, parameter count, median and p95 optimizer-step time, token throughput and peak CUDA memory. It uses the training config by default; override the micro-batch and accumulation count to compare configurations. It does not automatically increase batch size and saves no checkpoint. See [docs/TRAINING_PROFILE.md](docs/TRAINING_PROFILE.md) for interpretation and limitations.

### Generate a training budget (P6)

After profiling the target hardware, generate a budget from that profile and the exact verified shard manifest:

```powershell
python -m odin.training_plan --profile runs/rtx-profile.json --dataset data/token-shards/manifest.json --tokenizer artifacts/tokenizer.json --model-config config/model.json --training-config config/training.json --target-epochs 1.0 --output runs/odin-pretrain-plan.json --training-config-output runs/odin-pretrain-config.json --checkpoint checkpoints/odin-pretrain.pt --metrics runs/odin-pretrain/metrics.jsonl
```

The planner checks that profile, model, tokenizer and shard manifest still match, then calculates optimizer steps, expected train-token exposures and median/p95 runtime estimates. It writes a separate training config matching the measured profile and records a PowerShell command to run after review. It does not start training or create a checkpoint. See [docs/TRAINING_PLAN.md](docs/TRAINING_PLAN.md) for interpretation and limitations.

### Reduce activation memory during training (P7)

For deeper models or longer contexts, optionally enable activation checkpointing in the training config:

```json
{
  "activation_checkpointing": true
}
```

ODIN recomputes Transformer blocks during backpropagation instead of retaining all their intermediate activations. This can lower activation memory while increasing compute time; it does not reduce parameter or optimizer-state memory. The default is disabled. Preflight reports the setting, the profiler can compare both modes with `--activation-checkpointing` / `--no-activation-checkpointing`, and the setting is locked into checkpoint resume metadata. See [docs/ACTIVATION_CHECKPOINTING.md](docs/ACTIVATION_CHECKPOINTING.md) for the trade-off and limitations.

### Select FP32, FP16 or BF16 training precision (P8)

FP32 is the default. FP16 uses CUDA autocast and gradient scaling; BF16 uses CUDA autocast without GradScaler and is enabled only when the selected GPU reports BF16 support. In the training config, use `mixed_precision: true` for FP16 or `bfloat16: true` for BF16; never enable both. The profiler supports `--bfloat16` / `--no-bfloat16` and records the selected precision mode, while the training planner carries it into the generated config. See [docs/PRECISION_MODES.md](docs/PRECISION_MODES.md) for commands and limitations.

### Inspect a training run (P9)

After training, summarize the metrics log into JSON and Markdown:

```powershell
python -m odin.run_report --metrics runs/odin-pretrain/metrics.jsonl --output-json runs/odin-pretrain/report.json --output-markdown runs/odin-pretrain/report.md
```

By default, the report selects the last `run_id` in the metrics file; use `--run-id` to inspect a particular resumed or earlier run. It reports training/validation loss trends, best validation-loss step, generalization gap, throughput, memory, precision and activation-checkpointing settings. Use `--fail-on-warnings` to make mixed run settings or non-monotonic metric steps fail a CI/automation check. See [docs/RUN_DIAGNOSTICS.md](docs/RUN_DIAGNOSTICS.md) for interpretation and limitations.

### Run tests

```powershell
python -m unittest discover -s tests -v
```

### Train ODIN's tokenizer from scratch

```powershell
python -m odin.tokenizer_train --input data/corpus.txt --vocab-size 320
```

This writes `artifacts/tokenizer.json`. BPE training only sees the training prefix; the held-out tail is excluded from tokenizer fitting. If this file is absent, ODIN uses the built-in byte tokenizer.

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

### P14: audit instruction data and evaluate conversation behaviour

Before fine-tuning, audit a reviewed instruction dataset with the same loader used by training:

```powershell
python -m odin.instruction_audit --data data/instructions.jsonl --tokenizer artifacts/byte-bpe-clean-768.json --context-length 1024 --validation-fraction 0.1 --seed 42 --report runs/instruction-audit.json
```

Record a held-out baseline and compare it with the instruction-tuned checkpoint using the fixed conversation benchmark:

```powershell
python -m odin.conversation_eval --checkpoint runs/p9-learning-rate-sweep/trial-03/checkpoint.pt --dataset data/conversation_eval.v1.jsonl --output runs/conversation-baseline.json --device cuda
```

The benchmark reports response presence and expected phrase coverage. Phrase matching is a lexical proxy, not a semantic or factuality grader. The evaluation JSONL is held out and must not be used for training. See [docs/P14_INSTRUCTION_EVALUATION.md](docs/P14_INSTRUCTION_EVALUATION.md) for the full workflow and limitations.

### P15: first instruction-tuning pilot

P15 adds 200 original synthetic instruction conversations, a conservative pilot configuration, and a documented audit/preflight workflow. The seed dataset is `data/p15-instructions.seed.jsonl`; it must be reviewed and audited before training. Run the workflow in [docs/P15_INSTRUCTION_PILOT.md](docs/P15_INSTRUCTION_PILOT.md). The pilot writes a new checkpoint and does not overwrite P9 Trial03. The P14 conversation benchmark and raw-test data remain evaluation-only.

### Resume training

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
  core/model.py       RoPE Transformer, RMSNorm, SwiGLU, tied embeddings, fused SDPA, KV cache, optional activation checkpointing
  checkpoint.py       atomic save and safe checkpoint loading
  corpus.py            licensed-source corpus builder and provenance sidecar
  corpus_audit.py      corpus integrity verifier and quality-warning report
  shards.py            deterministic document-level token shard builder
  sharded_data.py      hash-verified memory-mapped datasets and uniform window sampler
  profile.py           hardware-aware training throughput and CUDA memory profiler
  precision.py         validated FP32/FP16/BF16 mode and CUDA capability selection
  training_plan.py     verified profile-to-training budget and config generator
  run_report.py        JSON/Markdown training loss, throughput and run-integrity report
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

## JARVIS foundation

ODIN includes a provider-neutral JARVIS contract and an `OdinProvider` that
runs the repository's own checkpoint. Optional microphone capture and Windows
speech output are available through `pip install -e ".[voice]"`; the chat CLI
can speak replies with `python -m odin.chat --speak-replies`. No Ollama, cloud
inference provider, or third-party pretrained model weights are included.
Speech recognition and wake-word activation remain future ODIN-native work.
See [docs/JARVIS.md](docs/JARVIS.md) for scope and limitations.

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
