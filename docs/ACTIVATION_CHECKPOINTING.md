# ODIN activation checkpointing (P7)

Activation checkpointing trades additional computation for lower saved-activation memory during training. Instead of retaining every intermediate activation from each Transformer block until backpropagation, ODIN recomputes a block's forward pass when gradients are calculated.

## Enable it for training

Activation checkpointing is opt-in. In a training configuration:

```json
{
  "activation_checkpointing": true
}
```

The setting applies to training forwards only. Evaluation and autoregressive generation remain on the normal forward path, and activation checkpointing cannot be combined with KV-cache generation.

Run preflight and training as usual:

```powershell
python -m odin.train --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --steps 300 --dry-run
python -m odin.train --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --steps 300 --checkpoint checkpoints/odin-pretrain.pt
```

The preflight explicitly shows whether activation checkpointing is enabled and explains that parameter and optimizer-state memory are unchanged. The feature only targets intermediate activation storage, so it does not eliminate the memory cost of model weights, gradients, AdamW state, logits, batches or CUDA workspaces.

## Profile the trade-off

Use the profiler to compare otherwise identical configurations:

```powershell
python -m odin.profile --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --device cuda --warmup-steps 3 --measure-steps 10 --no-activation-checkpointing --output runs/profile-standard.json

python -m odin.profile --data data/token-shards/manifest.json --data-format shards --model-config config/model.json --training-config config/training.json --tokenizer artifacts/tokenizer.json --device cuda --warmup-steps 3 --measure-steps 10 --activation-checkpointing --output runs/profile-checkpointed.json
```

The profiler reports peak allocated/reserved CUDA memory and median/p95 optimizer-step timing for the exact setting it used. It is a short measurement; compare profiles on the same machine, model, data, batch, accumulation, precision and power conditions.

## Resume behaviour

The activation-checkpointing setting is saved in checkpoint training metadata. Resume requires the same setting as the original run. Checkpoints created before P7 are treated as having the setting disabled, preserving compatibility for older runs that did not use this feature.

## Implementation and limitations

ODIN checkpoints each Transformer block using PyTorch's non-reentrant checkpoint API and preserves RNG state so dropout recomputation uses the same random masks. It is enabled only for training forwards without KV caching.

The feature can reduce activation memory for deeper or longer-context models, but the exact savings depend on sequence length, batch size, layer structure, attention implementation and framework version. Recomputing blocks increases compute time. It does not guarantee that a model or batch fits in VRAM, and no fixed memory-reduction percentage is promised. Benchmark the target model and hardware before committing to a long run.
