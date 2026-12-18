# P15 — First instruction-tuning pilot

## Scope

P15 adds an original, 200-conversation seed dataset and a conservative pilot configuration. It is built on P14 and leaves all existing checkpoints and evaluation datasets unchanged.

The seed set contains 170 single-turn examples and 30 multi-turn dialogues across:
- general explanations;
- arithmetic and measurement conversions;
- automotive fundamentals;
- Python programming;
- Polish, English and Swedish;
- writing and summarisation.

The examples are original synthetic content authored for this ODIN project at the repository owner's request. Each record includes a provenance declaration and `use_allowed: true` based on the user's authorization for this project. No third-party source text is intentionally included. These declarations describe how the examples were created; they are not an independent legal opinion or an external licence verification.

## Important data boundaries

Keep these files evaluation-only:
- `data/conversation_eval.v1.jsonl`
- `data/raw-test/`
- `data/test-sources.json`

Do not copy held-out benchmark records into the instruction dataset. P15 examples are separate original examples. Review the dataset and its answers before training.

## 1. Audit the dataset

Use the exact tokenizer from the P9 Trial03 checkpoint and the same 1024-token context:

```powershell
..\Odin\.venv\Scripts\python.exe -m odin.instruction_audit `
    --data "data\p15-instructions.seed.jsonl" `
    --tokenizer "..\Odin\artifacts\byte-bpe-clean-768.json" `
    --context-length 1024 `
    --validation-fraction 0.1 `
    --seed 42 `
    --report "runs\p15-instruction-audit.json"
```

Check that the audit reports 200 conversations, non-empty train and validation splits, and non-zero assistant target tokens in both splits. Read every warning.

## 2. Verify checkpoint compatibility

The trainer requires an exact match between the initialization checkpoint's model configuration and tokenizer. Run this from the P15 worktree root:

```powershell
..\Odin\.venv\Scripts\python.exe -c "from dataclasses import replace; from odin.checkpoint import load_checkpoint; from odin.config import load_model_config; from odin.tokenizer import load_tokenizer; tok=load_tokenizer('../Odin/artifacts/byte-bpe-clean-768.json'); cfg=replace(load_model_config('../Odin/runs/bpe-clean-768-model.json'), vocab_size=tok.vocab_size); ckpt=load_checkpoint('../Odin/runs/p9-learning-rate-sweep/trial-03/checkpoint.pt', 'cpu'); assert ckpt.get('config') == cfg.__dict__, 'Model config mismatch'; assert ckpt.get('tokenizer') == tok.to_dict(), 'Tokenizer mismatch'; print('P9 checkpoint, model config and tokenizer match.')"
```

This checks the checkpoint metadata without creating a model or changing weights.

## 3. Run trainer preflight only

```powershell
..\Odin\.venv\Scripts\python.exe -m odin.train `
    --data "data\p15-instructions.seed.jsonl" `
    --data-format instructions `
    --model-config "..\Odin\runs\bpe-clean-768-model.json" `
    --training-config "config\p15-instruction-training.json" `
    --tokenizer "..\Odin\artifacts\byte-bpe-clean-768.json" `
    --init-from "..\Odin\runs\p9-learning-rate-sweep\trial-03\checkpoint.pt" `
    --steps 60 `
    --device cuda `
    --checkpoint "checkpoints\odin-p15-instruction-pilot.pt" `
    --metrics "runs\p15-instruction-pilot\metrics.jsonl" `
    --dry-run
```

The proposed pilot uses micro-batch 1, gradient accumulation 4, FP16, 60 optimizer steps and a low learning rate of 1e-5. This is a conservative experiment configuration, not a claim that 60 steps is optimal. The dry-run validates dataset loading and reports workload and memory estimates; it does not allocate model weights, create a checkpoint or verify `--init-from` metadata. The separate compatibility check above is therefore required.

## 4. Training is a separate, deliberate step

Do not start the training command until the audit, checkpoint compatibility check and dry-run have been reviewed. The intended output is a new file:

`checkpoints/odin-p15-instruction-pilot.pt`

P9 Trial03 is the initialization source and must remain untouched. After the pilot, run the same P14 conversation benchmark and inspect all responses. Lexical phrase coverage alone is not enough to establish better answer quality.

## Limitations

This is a small first pilot. It can test whether the instruction-data pipeline works and provide an initial signal, but 200 examples cannot make a 14.46-million-parameter model a capable general-purpose assistant. A low benchmark score after one small run would not establish that the approach is ineffective; dataset scale, coverage, training schedule and model capacity all matter.
