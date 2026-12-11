# ODIN

An independently developed language-model project. ODIN starts with randomly initialized weights and a custom decoder-only Transformer. PyTorch is used only as the initial tensor/autograd/GPU backend.

## Requirements

- Python 3.12 recommended
- PyTorch (CPU or CUDA build)
- Windows 10/11, Linux, or macOS

No pretrained model is downloaded or used.

## Quick start (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

Install the PyTorch build appropriate for your machine from https://pytorch.org/get-started/locally/.
For an initial CPU-only smoke test, the regular `pip install torch` package is sufficient.

Then:

```powershell
python -m odin.train --steps 300
python -m odin.generate --prompt "ODIN"
```

The included `data/train.txt` is only a tiny smoke-test corpus. It is not sufficient to produce a capable assistant. The first run tests that the model, training loop, checkpointing, and generation work end-to-end.

## Project principles

1. Model weights start from random initialization.
2. No pretrained checkpoints, hosted AI APIs, or external model inference.
3. Dataset provenance and licenses must be checked before training.
4. Personality instructions influence runtime behaviour; they do not magically change model weights.
5. Tool execution and computer access are separate future modules and must require explicit permissions.

## Initial model

The starter configuration is deliberately small:
- byte-level tokenizer (256 possible byte values)
- decoder-only Transformer
- causal self-attention
- next-byte prediction objective
- AdamW optimizer
- checkpoint save/load

Byte tokenization avoids a downloaded vocabulary and keeps the first prototype simple. A trainable subword tokenizer can be implemented later.

## Current limitations

ODIN-0 is an engineering prototype, not a capable general-purpose AI. With the tiny included corpus it will mostly learn superficial patterns. Useful language modelling requires substantially more high-quality, legally usable training text and compute.
