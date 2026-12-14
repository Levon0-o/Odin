"""Hardware-aware training profiler; measures ODIN without saving checkpoints."""

import argparse
import json
import math
import os
import platform
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch

from odin.config import load_model_config
from odin.core.model import OdinModel
from odin.data import get_batch, load_and_split_data
from odin.hashes import sha256_file
from odin.optim import build_adamw_optimizer
from odin.precision import resolve_precision_mode
from odin.sharded_data import load_sharded_token_splits, tokenizer_fingerprint
from odin.tokenizer import load_tokenizer


def summarize_step_times(step_times, tokens_per_step):
    """Summarize measured optimizer-step timings using nearest-rank p95."""
    values = [float(value) for value in step_times]
    if not values or any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError("step_times must contain finite positive durations.")
    if isinstance(tokens_per_step, bool) or not isinstance(tokens_per_step, int):
        raise TypeError("tokens_per_step must be an integer.")
    if tokens_per_step < 1:
        raise ValueError("tokens_per_step must be at least one.")

    ordered = sorted(values)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    median_seconds = statistics.median(ordered)
    return {
        "measured_steps": len(ordered),
        "step_times_seconds": values,
        "median_step_seconds": median_seconds,
        "p95_step_seconds": ordered[p95_index],
        "minimum_step_seconds": ordered[0],
        "maximum_step_seconds": ordered[-1],
        "tokens_per_optimizer_step": tokens_per_step,
        "median_tokens_per_second": tokens_per_step / median_seconds,
        "estimated_tokens_per_day_at_median": int(
            tokens_per_step / median_seconds * 86_400
        ),
    }


def _hardware_report(device):
    report = {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "torch_version": str(torch.__version__),
        "torch_cuda_version": torch.version.cuda,
        "cpu": platform.processor() or platform.machine(),
        "cpu_logical_cores": os.cpu_count(),
        "torch_cpu_threads": torch.get_num_threads(),
    }
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        report["gpu"] = {
            "name": properties.name,
            "compute_capability": list(torch.cuda.get_device_capability(0)),
            "total_memory_bytes": int(total_bytes),
            "free_memory_before_model_bytes": int(free_bytes),
            "torch_device_index": 0,
        }
    else:
        report["gpu"] = None
    return report


def benchmark_training(
    config,
    train_data,
    *,
    device="cpu",
    batch_size=2,
    grad_accum_steps=1,
    warmup_steps=2,
    measure_steps=10,
    learning_rate=3e-4,
    weight_decay=0.1,
    grad_clip=1.0,
    mixed_precision=False,
    bfloat16=False,
    activation_checkpointing=False,
    seed=42,
):
    """Run warm-up and timed optimizer steps, returning a hardware report.

    Timed steps include batch sampling, host-to-device transfer, forward and
    backward passes, gradient clipping, and the optimizer update. They exclude
    validation, checkpoint serialization, and initial dataset/model loading.
    """
    integer_settings = {
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "warmup_steps": warmup_steps,
        "measure_steps": measure_steps,
        "seed": seed,
    }
    for name, value in integer_settings.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
    if batch_size < 1 or grad_accum_steps < 1 or measure_steps < 1 or warmup_steps < 0:
        raise ValueError(
            "batch_size, grad_accum_steps, and measure_steps must be positive; "
            "warmup_steps cannot be negative."
        )
    if learning_rate <= 0 or weight_decay < 0 or grad_clip <= 0:
        raise ValueError("learning_rate and grad_clip must be positive; weight_decay cannot be negative.")
    if not isinstance(activation_checkpointing, bool):
        raise TypeError("activation_checkpointing must be a boolean.")
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")

    precision = resolve_precision_mode(
        device,
        fp16_requested=bool(mixed_precision),
        bf16_requested=bfloat16,
    )
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    hardware = _hardware_report(device)
    use_mixed_precision = precision.mixed_precision
    use_bfloat16 = precision.bfloat16
    model = OdinModel(config).to(device)
    optimizer = build_adamw_optimizer(
        model,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
    )
    scaler = torch.cuda.amp.GradScaler() if precision.use_grad_scaler else None
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    tokens_per_step = batch_size * grad_accum_steps * config.context_length

    def optimizer_step():
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for _ in range(grad_accum_steps):
            x, y = get_batch(
                train_data,
                batch_size,
                config.context_length,
                device,
            )
            if precision.autocast_dtype is not None:
                with torch.autocast(
                    device_type="cuda",
                    dtype=precision.autocast_dtype,
                ):
                    _, loss = model(
                        x,
                        y,
                        activation_checkpointing=activation_checkpointing,
                    )
            else:
                _, loss = model(
                    x,
                    y,
                    activation_checkpointing=activation_checkpointing,
                )
            if scaler is not None:
                scaler.scale(loss / grad_accum_steps).backward()
            else:
                (loss / grad_accum_steps).backward()
            if not torch.isfinite(loss.detach()).item():
                raise RuntimeError("Training loss became non-finite during profiling.")
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

    if device == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    for _ in range(warmup_steps):
        optimizer_step()
    if device == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    step_times = []
    for _ in range(measure_steps):
        if device == "cuda":
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        optimizer_step()
        if device == "cuda":
            torch.cuda.synchronize(device)
        step_times.append(max(time.perf_counter() - started, 1e-9))

    timing = summarize_step_times(step_times, tokens_per_step)
    memory = {
        "peak_cuda_allocated_bytes": None,
        "peak_cuda_reserved_bytes": None,
        "free_cuda_memory_after_profile_bytes": None,
    }
    if device == "cuda":
        memory["peak_cuda_allocated_bytes"] = int(
            torch.cuda.max_memory_allocated(device)
        )
        memory["peak_cuda_reserved_bytes"] = int(
            torch.cuda.max_memory_reserved(device)
        )
        free_bytes, _ = torch.cuda.mem_get_info(device)
        memory["free_cuda_memory_after_profile_bytes"] = int(free_bytes)

    return {
        "format_version": 1,
        "device": device,
        "mixed_precision": use_mixed_precision,
        "bfloat16": use_bfloat16,
        "precision_mode": precision.name,
        "activation_checkpointing": activation_checkpointing,
        "model": {
            "parameter_count": parameter_count,
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "dropout": config.dropout,
        },
        "batch": {
            "micro_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum_steps,
            "effective_batch_size": batch_size * grad_accum_steps,
            "tokens_per_optimizer_step": tokens_per_step,
        },
        "profile": {
            "warmup_steps": warmup_steps,
            "measurement_steps": measure_steps,
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "gradient_clip": grad_clip,
            **timing,
        },
        "hardware": hardware,
        "memory": memory,
        "measurement_scope": (
            "Timed steps include batch sampling, host-to-device transfer, forward/backward, "
            "gradient clipping and optimizer updates. They exclude dataset/model loading, "
            "validation, checkpoint writes, and long-run thermal or power changes."
        ),
        "limitations": [
            "This is a short benchmark, not a guarantee of sustained long-run throughput.",
            "The measured configuration is the one supplied; the profiler does not automatically increase batch size.",
            "A successful profile does not guarantee that larger models, longer contexts or larger batches will fit.",
            "No checkpoint or model weights are saved by this command.",
        ],
    }


def validate_profile_output_path(output_path, protected_paths):
    """Refuse to overwrite any source file consumed by the profiler."""
    output = Path(output_path).resolve()
    protected = {Path(path).resolve() for path in protected_paths}
    if output in protected:
        raise ValueError(
            "--output must not overwrite the dataset, shard, model config, training config, or tokenizer."
        )
    return output


def _write_json_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark ODIN training throughput and GPU memory without saving a checkpoint."
    )
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--data-format", choices=("text", "shards"), default="text")
    parser.add_argument("--model-config", default="config/model.json")
    parser.add_argument("--training-config", default="config/training.json")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--grad-accum-steps", type=int)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--measure-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--grad-clip", type=float)
    parser.add_argument(
        "--mixed-precision",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the training config's CUDA FP16 setting.",
    )
    parser.add_argument(
        "--bfloat16",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the training config's CUDA BF16 setting.",
    )
    parser.add_argument(
        "--activation-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Override the training config's activation checkpointing setting.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="runs/training-profile.json")
    args = parser.parse_args()

    output_path = Path(args.output).resolve()
    protected_paths = {
        Path(args.data).resolve(),
        Path(args.model_config).resolve(),
        Path(args.training_config).resolve(),
        Path(args.tokenizer).resolve(),
    }
    try:
        output_path = validate_profile_output_path(output_path, protected_paths)
    except ValueError as error:
        parser.error(str(error))

    try:
        training_config = json.loads(
            Path(args.training_config).read_text(encoding="utf-8")
        )
        base_config = load_model_config(args.model_config)
        tokenizer = load_tokenizer(args.tokenizer)
        config = replace(base_config, vocab_size=tokenizer.vocab_size)

        if args.device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        device = (
            "cuda" if args.device == "auto" and torch.cuda.is_available()
            else "cpu" if args.device == "auto"
            else args.device
        )

        validation_fraction = float(training_config.get("validation_fraction", 0.1))
        if args.data_format == "text":
            train_data, validation_data, dataset_info = load_and_split_data(
                args.data,
                tokenizer,
                config.context_length,
                validation_fraction,
            )
        else:
            shard_manifest_path = Path(args.data).resolve()
            train_data, validation_data, dataset_info = load_sharded_token_splits(
                shard_manifest_path,
                tokenizer,
                config.context_length,
            )
            shard_manifest = json.loads(shard_manifest_path.read_text(encoding="utf-8"))
            for shard_record in shard_manifest.get("shards", []):
                if isinstance(shard_record, dict) and isinstance(shard_record.get("path"), str):
                    protected_paths.add((shard_manifest_path.parent / shard_record["path"]).resolve())
            output_path = validate_profile_output_path(output_path, protected_paths)

        batch_size = (
            args.batch_size
            if args.batch_size is not None
            else int(training_config["batch_size"])
        )
        grad_accum_steps = (
            args.grad_accum_steps
            if args.grad_accum_steps is not None
            else int(training_config.get("grad_accum_steps", 1))
        )
        mixed_precision = (
            training_config.get("mixed_precision", False)
            if args.mixed_precision is None
            else args.mixed_precision
        )
        bfloat16 = (
            training_config.get("bfloat16", False)
            if args.bfloat16 is None
            else args.bfloat16
        )
        if not isinstance(mixed_precision, bool) or not isinstance(bfloat16, bool):
            raise ValueError("mixed_precision and bfloat16 must be true or false in the training config.")
        if mixed_precision and bfloat16:
            raise ValueError("FP16 and BF16 cannot be enabled together.")
        activation_checkpointing = (
            training_config.get("activation_checkpointing", False)
            if args.activation_checkpointing is None
            else args.activation_checkpointing
        )
        if not isinstance(activation_checkpointing, bool):
            raise ValueError("activation_checkpointing must be true or false in the training config.")
        result = benchmark_training(
            config,
            train_data,
            device=device,
            batch_size=batch_size,
            grad_accum_steps=grad_accum_steps,
            warmup_steps=args.warmup_steps,
            measure_steps=args.measure_steps,
            learning_rate=(
                args.learning_rate
                if args.learning_rate is not None
                else float(training_config["learning_rate"])
            ),
            weight_decay=(
                args.weight_decay
                if args.weight_decay is not None
                else float(training_config["weight_decay"])
            ),
            grad_clip=(
                args.grad_clip
                if args.grad_clip is not None
                else float(training_config.get("grad_clip", 1.0))
            ),
            mixed_precision=mixed_precision,
            bfloat16=bfloat16,
            activation_checkpointing=activation_checkpointing,
            seed=args.seed,
        )
        result["dataset"] = {
            "path": str(Path(args.data)),
            "format": args.data_format,
            "sha256": sha256_file(args.data),
            "total_tokens": int(dataset_info["total_tokens"]),
            "train_tokens": int(dataset_info["train_tokens"]),
            "validation_tokens": int(dataset_info["validation_tokens"]),
            "storage_mode": dataset_info.get("storage_mode"),
            "train_shards": dataset_info.get("train_shards"),
            "validation_shards": dataset_info.get("validation_shards"),
            "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
            "tokenizer_type": type(tokenizer).__name__,
        }
        _write_json_atomic(output_path, result)
    except torch.cuda.OutOfMemoryError:
        parser.error(
            "CUDA ran out of memory during the profile. Reduce --batch-size or "
            "--grad-accum-steps, or use a shorter model context before profiling again."
        )
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, RuntimeError) as error:
        parser.error(str(error))

    timing = result["profile"]
    print(f"Profile report: {output_path}")
    hardware_name = (result["hardware"].get("gpu") or {}).get("name") or result["hardware"].get("cpu")
    print(f"Device: {result['device']} ({hardware_name})")
    print(f"Parameters: {result['model']['parameter_count']:,}")
    print(
        f"Batch: {result['batch']['micro_batch_size']} x "
        f"{result['batch']['gradient_accumulation_steps']} | "
        f"context {result['model']['context_length']}"
    )
    print(
        f"Median step: {timing['median_step_seconds']:.4f}s | "
        f"p95: {timing['p95_step_seconds']:.4f}s"
    )
    print(
        f"Median throughput: {timing['median_tokens_per_second']:,.0f} tokens/s"
    )
    if result["device"] == "cuda":
        print(
            "Peak CUDA memory allocated: "
            f"{result['memory']['peak_cuda_allocated_bytes'] / (1024 ** 3):.2f} GiB"
        )
    print("No checkpoint or model weights were saved.")


if __name__ == "__main__":
    main()
