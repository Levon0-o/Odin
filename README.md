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
- Decoder-only Transformer with causal self-attention.
- Random parameter initialization.
- Next-token training objective with AdamW.
- Chronological train/validation split.
- Periodic train and validation loss measurement.
- Checkpoints containing model configuration, training metadata, dataset sizes, and final metrics.
- Unit tests for tokenization, data batching, model shapes, gradients, and causal masking.

The included `data/train.txt` is a tiny smoke-test corpus. It verifies the pipeline only; it is not sufficient to produce a capable assistant.

## Requirements

- Python 3.12 recommended
- PyTorch 2.2 or newer
- Windows 10/11, Linux, or macOS

Install the PyTorch build suitable for your hardware from the [official PyTorch selector](https://pytorch.org/get-started/locally/).

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

### Run tests

```powershell
python -m unittest discover -s tests -v
```

### Train ODIN from random initialization

```powershell
python -m odin.train --steps 300
```

Choose a device explicitly if needed:

```powershell
python -m odin.train --steps 300 --device cpu
python -m odin.train --steps 300 --device cuda
```

### Generate text

```powershell
python -m odin.generate --prompt "ODIN" --tokens 120
```

The generated text from the smoke-test corpus will not be meaningful. The goal is to verify the complete training/checkpoint/generation path.

## Architecture

```text
odin/
  core/model.py       Transformer, attention, feed-forward blocks
  data.py             dataset splitting and next-token batches
  tokenizer.py        reversible byte tokenizer
  train.py            training, evaluation, checkpoint metadata
  generate.py         checkpoint loading and autoregressive generation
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

1. Establish passing tests and reproducible baseline metrics.
2. Add robust checkpoint resume and experiment logging.
3. Build a tokenizer suitable for larger corpora.
4. Add dataset manifests, licensing/provenance checks, and scalable data pipelines.
5. Implement a small C++ tensor backend and compare it numerically with PyTorch.
6. Add instruction tuning, memory, and controlled tool use only after the language model foundation is reliable.

## Training data

Only use datasets whose provenance and license permit the intended use. Keep dataset manifests and preprocessing scripts in version control; do not commit large datasets or private material.
