# ODIN training budget planner (P6)

P6 turns a P5 hardware profile and the exact P4 token-shard manifest into a reproducible training budget. It verifies that the profile still matches the current model config, tokenizer and dataset before calculating steps and runtime.

## Create a plan

After building/auditing the permitted corpus, fitting the tokenizer on training-side documents, and building token shards, profile the actual target machine as described in [TRAINING_PROFILE.md](TRAINING_PROFILE.md). Then request a budget:

```powershell
python -m odin.training_plan --profile runs/rtx-profile.json --dataset data/token-shards/manifest.json --tokenizer artifacts/tokenizer.json --model-config config/model.json --training-config config/training.json --target-epochs 1.0 --output runs/odin-pretrain-plan.json --training-config-output runs/odin-pretrain-config.json --checkpoint checkpoints/odin-pretrain.pt --metrics runs/odin-pretrain/metrics.jsonl
```

Choose exactly one target:

- `--target-steps N`: exact optimizer-step count.
- `--target-tokens N`: target token presentations, rounded up to full optimizer steps.
- `--target-epochs N`: approximate number of training-token exposures, rounded up to full optimizer steps.

The planner writes two files: a JSON plan and a training config matching the measured micro-batch, gradient accumulation, FP16/BF16 precision mode, activation-checkpointing mode, optimizer settings, validation split and target-step count. The report includes dataset/profile/tokenizer fingerprints, expected train-token passes, median and p95 runtime estimates, an exact PowerShell training command, and explicit limitations.

## Run only after reviewing the plan

The planner does not start training. Inspect the JSON report and the generated config first. The command it records can be run separately once the data, settings, licence review and hardware budget are acceptable. It starts from random initialization unless deliberately changed to initialize from an existing ODIN checkpoint.

## What is verified

- Profile tokenizer fingerprint matches the supplied tokenizer.
- Profile vocabulary, model dimensions, dropout and parameter count match the supplied model config.
- The P4 shard manifest hash and train/validation token counts match the profile.
- The sharded loader verifies individual shard hashes, storage format, token IDs and paths.
- Plan/config outputs and the proposed checkpoint/metrics paths are checked against input and shard paths to avoid accidental overwrites.
- The generated config is checked for valid batch sizes, optimizer values, warmup, precision mode and validation fraction.

## Interpreting estimates

Runtime is estimated from the P5 median and p95 optimizer-step measurements. It excludes process startup, dataset/model loading, validation, checkpoint serialization, downtime and changes in thermal or power behaviour. A short profile is not a guarantee of long-run speed.

“Equivalent train-token passes” is an exposure estimate based on planned token presentations divided by the number of training tokens. ODIN samples random windows from memory-mapped shards; this does not mean every token is visited exactly once per pass.

A training plan budgets compute. It does not predict convergence, model quality, factual accuracy or useful language capability. Meaningful pretraining still requires an adequately large, diverse and properly licensed corpus. Synthetic CI fixtures are only pipeline tests and are not capability training data.
