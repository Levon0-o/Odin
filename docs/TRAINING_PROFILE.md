# ODIN training profiler (P5)

The profiler measures ODIN's current model and training step on the selected device before committing to a long training run. It does not update a checkpoint or save model weights. Its only output file is the JSON profile report.

## Profile the sharded corpus on the GPU

First build and audit the corpus, train the tokenizer on the training-side documents, and build token shards as described in [SHARDED_TRAINING.md](SHARDED_TRAINING.md). Then profile the real training dataset:

```powershell
python -m odin.profile --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --device cuda --warmup-steps 3 --measure-steps 10 --output runs/rtx-profile.json
```

The profiler verifies the shard manifest and hashes in the same way as the trainer. It uses the batch size, gradient-accumulation count, optimizer hyperparameters and FP16/BF16 precision settings from the training config unless explicitly overridden.

## Test a smaller micro-batch

The micro-batch controls the activation footprint. Gradient accumulation increases the effective batch without increasing the number of sequences resident in one micro-batch:

```powershell
python -m odin.profile --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --device cuda --batch-size 2 --grad-accum-steps 8 --warmup-steps 3 --measure-steps 10 --output runs/rtx-profile-small-batch.json
```

To compare FP32, CUDA FP16 and CUDA BF16, use `--no-mixed-precision`, `--mixed-precision`, `--bfloat16` or `--no-bfloat16`. FP16 and BF16 cannot be enabled together. BF16 is rejected unless the selected CUDA device reports support; CPU runs use FP32.

## What the report contains

- Hardware and software identification: GPU name, compute capability, total/free VRAM before model allocation, CPU information, PyTorch version and CUDA build.
- Exact model parameter count and model dimensions.
- Precision mode (FP32, FP16 or BF16), activation-checkpointing mode, micro-batch, gradient accumulation, effective batch and tokens per optimizer step.
- Warm-up count, measured step durations, median and p95 step time, median tokens per second and an explicitly extrapolated tokens-per-day estimate.
- Peak CUDA allocated/reserved memory and free memory after the profile.

The timed region includes batch sampling, host-to-device transfer, forward/backward, gradient clipping and the optimizer update. It excludes data/model loading, validation and checkpoint writes. The profiler does not automatically sweep batch sizes or modify training settings. Run separate profiles for configurations you want to compare. Use `--activation-checkpointing` or `--no-activation-checkpointing` to compare the memory/compute trade-off explicitly; the selected setting is recorded in the JSON report.

## Interpretation and limitations

Treat a profile as a short hardware measurement, not a sustained training guarantee. Long runs can have different throughput due to thermal limits, power settings, filesystem behavior, validation, checkpoint serialization and larger data distribution effects. The profiler does not predict whether a bigger model or context will fit. Use the actual target model config and real sharded dataset, and keep enough VRAM headroom for activations and temporary workspaces.

The measured model begins from random initialization. This command measures compute throughput only; it does not demonstrate language understanding, learning quality or training convergence. It writes no checkpoint and does not change the supplied dataset or tokenizer.
