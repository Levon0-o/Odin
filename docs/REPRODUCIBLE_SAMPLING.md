# ODIN reproducible training sampler (P4)

ODIN uses a dedicated CPU random-number generator for training-batch selection. This keeps the sequence of training windows independent from the model's dropout RNG and the random batches used by periodic loss evaluation.

## What is saved

Every new training checkpoint stores `training.data_rng_state`, alongside the existing model, optimizer, scaler, and global RNG state. On resume, ODIN restores this generator before drawing the next training batch. Both text pretraining and assistant-masked instruction fine-tuning use the same mechanism.

The generator state is updated only when a training batch is sampled. Evaluation can draw random batches without changing the next training batch after a checkpoint is restored.

## Backward compatibility

Checkpoints created before P4 do not contain `data_rng_state`. When such a checkpoint is resumed, ODIN retains the legacy global-RNG sampling path so continuation remains compatible with its previous sampling sequence. New checkpoints created from that legacy path retain a null sampler state until a new training run is started.

## Reproducibility boundary

This makes data-window selection reproducible across checkpoint/resume on the same dataset, tokenizer, seed, and compatible runtime. It does not promise bitwise-identical model weights across different GPU architectures, driver versions, PyTorch builds, or nondeterministic kernels. CUDA nondeterminism, hardware changes, and software versions remain separate sources of variation.

## Verification

The unit tests verify exact next-batch replay from a saved generator state, separation from global Torch RNG state, text and instruction sampling, and checkpoint serialization.
