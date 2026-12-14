"""Hardware-aware synthetic training benchmark for ODIN."""

import argparse
from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import statistics
import time

import torch

from odin.config import load_model_config
from odin.core.model import OdinModel
from odin.optim import build_adamw_optimizer
from odin.preflight import estimate_parameter_count
from odin.tokenizer import load_tokenizer


def _validate_positive_integer(name, value, *, allow_zero=False):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        comparison = "cannot be negative" if allow_zero else "must be at least 1"
        raise ValueError(f"{name} {comparison}.")
    return value


def _hardware_info(device):
    info = {
        "device": device,
        "torch_version": str(torch.__version__),
        "cuda_runtime_version": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "gpu_name": None,
        "gpu_compute_capability": None,
        "gpu_total_memory_bytes": None,
        "gpu_free_memory_bytes_before": None,
    }
    if device == "cuda":
        properties = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        info.update({
            "gpu_name": properties.name,
            "gpu_compute_capability": f"{properties.major}.{properties.minor}",
            "gpu_total_memory_bytes": total_bytes,
            "gpu_free_memory_bytes_before": free_bytes,
            "gpu_multiprocessors": properties.multi_processor_count,
        })
    return info


def benchmark_training(
    model_config,
    batch_sizes,
    *,
    steps=10,
    warmup_steps=2,
    grad_accum_steps=1,
    device="auto",
    mixed_precision=False,
    learning_rate=3e-4,
    weight_decay=0.1,
    grad_clip=1.0,
    seed=42,
):
    """Measure ODIN training-step throughput and peak device memory.

    Synthetic token IDs are used so this measures model/optimizer compute,
    rather than tokenizer, storage, network, or corpus quality. No checkpoint
    or model weights are written.
    """
    _validate_positive_integer("steps", steps)
    _validate_positive_integer("warmup_steps", warmup_steps, allow_zero=True)
    _validate_positive_integer("grad_accum_steps", grad_accum_steps)
    _validate_positive_integer("seed", seed, allow_zero=True)
    if not isinstance(batch_sizes, (list, tuple)) or not batch_sizes:
        raise ValueError("batch_sizes must be a non-empty list or tuple.")
    for value in batch_sizes:
        _validate_positive_integer("batch size", value)
    if len(set(batch_sizes)) != len(batch_sizes):
        raise ValueError("batch_sizes cannot contain duplicates.")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive.")
    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative.")
    if grad_clip <= 0:
        raise ValueError("grad_clip must be positive.")

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda.")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    if mixed_precision and device != "cuda":
        raise ValueError("Mixed precision benchmarking requires CUDA.")

    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    hardware = _hardware_info(device)

    results = []
    for batch_size in batch_sizes:
        model = None
        optimizer = None
        scaler = None
        status = "ok"
        error_message = None
        elapsed_samples = []
        peak_memory = None
        memory_tracking_started = False
        try:
            model = OdinModel(model_config).to(device)
            model.train()
            optimizer = build_adamw_optimizer(
                model,
                learning_rate=learning_rate,
                weight_decay=weight_decay,
            )
            scaler = torch.cuda.amp.GradScaler() if mixed_precision else None
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats(0)
                memory_tracking_started = True

            total_steps = warmup_steps + steps
            tokens_per_optimizer_step = (
                batch_size * grad_accum_steps * model_config.context_length
            )
            for step_index in range(total_steps):
                if device == "cuda":
                    torch.cuda.synchronize(0)
                step_started = time.perf_counter()
                optimizer.zero_grad(set_to_none=True)

                for _ in range(grad_accum_steps):
                    token_stream = torch.randint(
                        0,
                        model_config.vocab_size,
                        (batch_size, model_config.context_length + 1),
                        device=device,
                        dtype=torch.long,
                    )
                    inputs = token_stream[:, :-1]
                    targets = token_stream[:, 1:]

                    if scaler is not None:
                        with torch.autocast(device_type="cuda", dtype=torch.float16):
                            _, loss = model(inputs, targets)
                        scaler.scale(loss / grad_accum_steps).backward()
                    else:
                        _, loss = model(inputs, targets)
                        (loss / grad_accum_steps).backward()

                if scaler is not None:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                if device == "cuda":
                    torch.cuda.synchronize(0)
                elapsed = time.perf_counter() - step_started
                if step_index >= warmup_steps:
                    elapsed_samples.append(max(elapsed, 1e-9))

            if device == "cuda":
                peak_memory = int(torch.cuda.max_memory_allocated(0))
            mean_step_seconds = statistics.mean(elapsed_samples)
            results.append({
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum_steps,
                "effective_batch_size": batch_size * grad_accum_steps,
                "context_length": model_config.context_length,
                "tokens_per_optimizer_step": tokens_per_optimizer_step,
                "measured_steps": steps,
                "mean_step_seconds": mean_step_seconds,
                "steps_per_second": 1.0 / mean_step_seconds,
                "tokens_per_second": tokens_per_optimizer_step / mean_step_seconds,
                "peak_cuda_memory_bytes": peak_memory,
                "status": status,
            })
        except (torch.cuda.OutOfMemoryError, MemoryError) as error:
            status = "out_of_memory"
            error_message = str(error).strip() or type(error).__name__
        except RuntimeError as error:
            if "out of memory" not in str(error).lower():
                raise
            status = "out_of_memory"
            error_message = str(error).strip()
        finally:
            del scaler
            del optimizer
            del model
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()

        if status != "ok":
            if device == "cuda" and memory_tracking_started:
                try:
                    peak_memory = int(torch.cuda.max_memory_allocated(0))
                except RuntimeError:
                    peak_memory = None
            results.append({
                "batch_size": batch_size,
                "grad_accum_steps": grad_accum_steps,
                "effective_batch_size": batch_size * grad_accum_steps,
                "context_length": model_config.context_length,
                "tokens_per_optimizer_step": (
                    batch_size * grad_accum_steps * model_config.context_length
                ),
                "measured_steps": 0,
                "mean_step_seconds": None,
                "steps_per_second": None,
                "tokens_per_second": None,
                "peak_cuda_memory_bytes": peak_memory,
                "status": status,
                "error": error_message,
            })

    successful = [item for item in results if item["status"] == "ok"]
    recommendation = {
        "fastest_micro_batch_size": (
            max(successful, key=lambda item: item["tokens_per_second"])["batch_size"]
            if successful else None
        ),
        "largest_successful_micro_batch_size": (
            max(item["batch_size"] for item in successful)
            if successful else None
        ),
        "basis": (
            "Highest measured synthetic training tokens/second among successful candidates. "
            "Validate the selected size with the real corpus and normal training preflight."
        ),
    }
    return {
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "benchmark": "synthetic_training_step",
        "model": model_config.__dict__,
        "parameter_count": estimate_parameter_count(model_config),
        "settings": {
            "steps": steps,
            "warmup_steps": warmup_steps,
            "grad_accum_steps": grad_accum_steps,
            "mixed_precision": bool(mixed_precision),
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "grad_clip": grad_clip,
            "seed": seed,
        },
        "hardware": hardware,
        "results": results,
        "recommendation": recommendation,
        "limitations": [
            "Synthetic tokens isolate model/optimizer compute; this does not benchmark tokenizer, disk I/O, data quality, or end-to-end corpus throughput.",
            "Short runs are directional measurements and can be affected by thermal state, background GPU use, allocator state, and clock variation.",
            "Peak allocated CUDA memory is not total device memory usage and does not guarantee that a larger real training run will fit.",
            "Successful benchmark steps do not train or save an ODIN checkpoint.",
        ],
    }


def _parse_batch_sizes(value):
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError("Batch sizes must be comma-separated integers.") from error
    if not values or any(item < 1 for item in values):
        raise argparse.ArgumentTypeError("Provide one or more positive batch sizes.")
    if len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("Batch sizes cannot contain duplicates.")
    return values


def _write_json_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(
        description="Benchmark ODIN's synthetic training throughput and device memory."
    )
    parser.add_argument("--model-config", default="config/model.json")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-sizes", type=_parse_batch_sizes, default=[1, 2, 4, 8])
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup-steps", type=int, default=2)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--mixed-precision",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Benchmark CUDA FP16 training steps.",
    )
    parser.add_argument("--output", help="Optional path for the JSON benchmark report.")
    args = parser.parse_args()

    try:
        tokenizer = load_tokenizer(args.tokenizer)
        config = load_model_config(args.model_config)
        config.vocab_size = tokenizer.vocab_size
        report = benchmark_training(
            config,
            args.batch_sizes,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            grad_accum_steps=args.grad_accum_steps,
            device=args.device,
            mixed_precision=args.mixed_precision,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            grad_clip=args.grad_clip,
            seed=args.seed,
        )
    except (OSError, ValueError, TypeError) as error:
        parser.error(str(error))

    if args.output:
        _write_json_atomic(args.output, report)
        print(f"Benchmark report: {args.output}")

    hardware = report["hardware"]
    print(f"ODIN synthetic training benchmark — {hardware['device'].upper()}")
    print(f"PyTorch: {hardware['torch_version']} | CUDA runtime: {hardware['cuda_runtime_version']}")
    if hardware["gpu_name"]:
        print(
            f"GPU: {hardware['gpu_name']} | "
            f"{hardware['gpu_total_memory_bytes'] / (1024 ** 3):.2f} GiB total"
        )
    print(
        f"Model: {report['model']['d_model']} width, "
        f"{report['model']['n_layers']} layers, "
        f"context {report['model']['context_length']}"
    )
    print("batch | effective | tokens/step | tokens/sec | peak CUDA memory | status")
    for item in report["results"]:
        throughput = (
            f"{item['tokens_per_second']:.0f}"
            if item["tokens_per_second"] is not None else "—"
        )
        peak = (
            f"{item['peak_cuda_memory_bytes'] / (1024 ** 2):.1f} MiB"
            if item["peak_cuda_memory_bytes"] is not None else "—"
        )
        print(
            f"{item['batch_size']:>5} | {item['effective_batch_size']:>9} | "
            f"{item['tokens_per_optimizer_step']:>11,} | {throughput:>10} | "
            f"{peak:>16} | {item['status']}"
        )
    print(
        "Fastest measured micro-batch: "
        f"{report['recommendation']['fastest_micro_batch_size']}"
    )
    print("No checkpoint was created; synthetic tokens only.")


if __name__ == "__main__":
    main()
