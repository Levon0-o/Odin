# ODIN training precision modes (P8)

ODIN supports FP32, CUDA FP16 and CUDA BF16 training. FP32 remains the default. FP16 and BF16 are mutually exclusive.

## Select a mode

In the training config:

```json
{
  "mixed_precision": false,
  "bfloat16": true
}
```

- **FP32:** set both flags to `false`.
- **FP16:** set `mixed_precision: true` and `bfloat16: false`. ODIN uses CUDA FP16 autocast and GradScaler.
- **BF16:** set `mixed_precision: false` and `bfloat16: true`. ODIN uses CUDA BF16 autocast without GradScaler.

BF16 is rejected unless the selected CUDA device reports BF16 support. It is not silently downgraded. BF16 currently requires CUDA; an FP16 request on CPU retains the existing fallback to FP32.

## Profile the mode first

The profiler uses the training config by default and supports explicit overrides:

```powershell
python -m odin.profile --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --device cuda --warmup-steps 3 --measure-steps 10 --no-mixed-precision --no-bfloat16 --output runs/profile-fp32.json

python -m odin.profile --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --device cuda --warmup-steps 3 --measure-steps 10 --bfloat16 --no-mixed-precision --output runs/profile-bf16.json
```

A BF16 profile is only produced if the selected device reports BF16 support. Reports include `precision_mode`, the FP16/BF16 flags, and measured throughput and memory. Compare profiles on the same GPU, model, data, batch, accumulation, activation-checkpointing mode and power conditions.

## Training and resume

The selected precision flags are stored in checkpoint training settings and in per-step metrics. Resuming with different FP16/BF16 settings is rejected. BF16 does not use or require GradScaler state; FP16 does.

The profile-driven training planner carries the selected mode into its generated training config. It verifies the tokenizer/model/shard fingerprints just as it does for other settings.

## Limits

BF16 support is a hardware capability check, not a guarantee of higher throughput or lower memory for every workload. FP16 may be faster or more memory-efficient on some devices and models. Neither mode changes the underlying model architecture or supplies pretrained knowledge. Benchmark the exact model and dataset on the target GPU before starting long training.
