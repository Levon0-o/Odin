# ODIN hardware benchmark (P6)

The benchmark runs short synthetic training steps using ODIN's actual Transformer and AdamW optimizer. It measures candidate micro-batch throughput and, on CUDA, peak allocated device memory. It does not download data, use an external model, change project configuration, or save a model checkpoint.

## Run on the target machine

Start with the exact model configuration and tokenizer intended for the next training stage:

```powershell
python -m odin.benchmark --model-config config/reasoning-model.json --tokenizer artifacts/reasoning-tokenizer.json --device cuda --batch-sizes 1,2,4 --steps 10 --warmup-steps 2 --grad-accum-steps 4 --mixed-precision --output runs/hardware-benchmark.json
```

For the default base model, replace `config/reasoning-model.json` and the tokenizer path with the files that the actual run will use. Candidate micro-batches are tested independently. A candidate that runs out of CUDA memory is recorded as `out_of_memory`; the benchmark continues to the other candidates where possible.

The JSON report includes:

- GPU name, compute capability, total/free VRAM before measurement, PyTorch version, and CUDA runtime.
- Exact model parameter count and model configuration.
- Micro-batch size, gradient accumulation, effective batch, and tokens per optimizer step.
- Mean optimizer-step time, steps per second, and synthetic training tokens per second.
- Peak CUDA memory allocated for each successful or failed candidate where available.
- The fastest successful micro-batch and largest successful micro-batch, based on the candidates tested.

## Choosing settings

Use the fastest successful batch size as a starting point, not a guarantee. A larger run may require more memory due to longer training, validation, checkpointing, different tokenizer vocabulary, CUDA allocator state, or other applications using the GPU. Always run the normal corpus-backed training preflight before allocating a long run.

The benchmark does not auto-edit `config/training.json`. Choose gradient accumulation separately to reach the desired effective batch without increasing micro-batch memory. Keep enough VRAM headroom for the operating system, desktop compositor, and other GPU workloads.

## Measurement limits

The benchmark uses synthetic token IDs and includes random input generation in the timed step. It measures model/optimizer compute, not corpus storage, BPE cache loading, data quality, network access, or full-run stability. Short measurements vary with temperature, clocks, background GPU use, driver/runtime versions, and batch order. Peak allocated CUDA memory is not the same as all VRAM consumed by the device.
