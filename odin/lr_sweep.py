"""Controlled learning-rate experiments evaluated on a fixed held-out corpus.

Every candidate starts from the same random initialization seed and receives the
same data, tokenizer, model shape, batch settings, and optimizer-step budget.
Only the base learning rate (and its proportionally scaled minimum) changes.
"""

import argparse
import copy
import json
import math
import platform
import subprocess
import sys
from pathlib import Path

import torch

from odin.config import load_model_config
from odin.evaluate_bpb import evaluate_checkpoint, load_evaluation_documents
from odin.hashes import sha256_file
from odin.tokenizer import load_tokenizer


def parse_learning_rates(value):
    """Parse a comma-separated sequence of distinct positive learning rates."""
    try:
        rates = [float(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "Learning rates must be comma-separated numbers."
        ) from error

    if len(rates) < 2:
        raise argparse.ArgumentTypeError("Provide at least two learning rates.")
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise argparse.ArgumentTypeError("Learning rates must be finite and positive.")
    if len(set(rates)) != len(rates):
        raise argparse.ArgumentTypeError("Learning rates cannot contain duplicates.")
    return rates


def build_trial_training_config(base_config, learning_rate, steps=None):
    """Copy a training config and change only the learning-rate schedule."""
    config = copy.deepcopy(base_config)
    base_rate = float(config["learning_rate"])
    base_minimum = float(config.get("min_learning_rate", base_rate * 0.1))
    if not math.isfinite(base_rate) or base_rate <= 0:
        raise ValueError("Base learning_rate must be finite and positive.")
    if not math.isfinite(base_minimum) or not 0 <= base_minimum <= base_rate:
        raise ValueError("Base min_learning_rate must be between zero and learning_rate.")

    minimum_ratio = base_minimum / base_rate
    config["learning_rate"] = float(learning_rate)
    config["min_learning_rate"] = float(learning_rate) * minimum_ratio

    if steps is not None:
        if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
            raise ValueError("steps must be a positive integer.")
        old_horizon = int(config.get("lr_decay_steps", config.get("max_steps", steps)))
        old_warmup = int(config.get("warmup_steps", 0))
        if old_horizon < 1 or old_warmup < 0 or old_warmup >= old_horizon:
            raise ValueError("Base LR schedule requires 0 <= warmup_steps < lr_decay_steps.")
        warmup_fraction = old_warmup / old_horizon
        config["max_steps"] = steps
        config["lr_decay_steps"] = steps
        config["warmup_steps"] = min(steps - 1, int(round(warmup_fraction * steps)))

    return config


def _write_json_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _read_final_metric(path, expected_step):
    metric_path = Path(path)
    if not metric_path.is_file():
        raise FileNotFoundError(f"Training metrics file was not created: {metric_path}")

    last = None
    with metric_path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid metrics JSON at line {line_number}: {metric_path}"
                ) from error
            if not isinstance(value, dict):
                raise ValueError(f"Metrics line {line_number} must contain an object.")
            last = value

    if last is None:
        raise ValueError(f"Training metrics file is empty: {metric_path}")
    if last.get("step") != expected_step:
        raise ValueError(
            f"Final metrics step is {last.get('step')!r}; expected {expected_step}."
        )

    result = {}
    for key in (
        "train_loss",
        "validation_loss",
        "learning_rate",
        "tokens_per_second",
        "steps_per_second",
        "peak_cuda_memory_mb",
        "elapsed_seconds",
        "total_tokens_seen",
        "session_tokens_seen",
    ):
        value = last.get(key)
        if value is not None:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ValueError(f"Final metric {key} must be finite.")
            result[key] = numeric
    result["step"] = expected_step
    return result


def _resolved_device(device):
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available.")
    return device


def run_learning_rate_sweep(
    *,
    data,
    model_config,
    training_config,
    tokenizer,
    evaluation_data=None,
    evaluation_manifest=None,
    evaluation_data_root=None,
    output_dir,
    learning_rates,
    steps=None,
    seed=None,
    device="auto",
    token_cache=None,
    context_mode="bytes",
    byte_context=1024,
    continue_on_error=False,
    runner=None,
    evaluator=None,
):
    """Train matched learning-rate trials and compare them on identical documents."""
    runner = runner or subprocess.run
    evaluator = evaluator or evaluate_checkpoint

    if not isinstance(learning_rates, (list, tuple)) or len(learning_rates) < 2:
        raise ValueError("At least two learning rates are required.")
    rates = [float(rate) for rate in learning_rates]
    if any(not math.isfinite(rate) or rate <= 0 for rate in rates):
        raise ValueError("Learning rates must be finite and positive.")
    if len(set(rates)) != len(rates):
        raise ValueError("Learning rates cannot contain duplicates.")
    if context_mode not in ("tokens", "bytes"):
        raise ValueError("context_mode must be tokens or bytes.")
    if context_mode == "bytes" and (
        isinstance(byte_context, bool) or not isinstance(byte_context, int) or byte_context < 1
    ):
        raise ValueError("byte_context must be a positive integer.")

    data_path = Path(data).resolve()
    model_path = Path(model_config).resolve()
    training_path = Path(training_config).resolve()
    tokenizer_path = Path(tokenizer).resolve()
    cache_path = Path(token_cache).resolve() if token_cache is not None else None
    for label, path in (
        ("Training data", data_path),
        ("Model config", model_path),
        ("Training config", training_path),
        ("Tokenizer", tokenizer_path),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} does not exist: {path}")
    if cache_path is not None and not cache_path.is_file():
        raise FileNotFoundError(f"Token cache does not exist: {cache_path}")

    # Parse the inputs before creating any output or starting a costly trial.
    load_model_config(model_path)
    load_tokenizer(tokenizer_path)
    base_training = json.loads(training_path.read_text(encoding="utf-8"))
    if not isinstance(base_training, dict):
        raise ValueError("Training config must contain a JSON object.")

    if evaluation_manifest is not None:
        if evaluation_data:
            raise ValueError("Use evaluation_data or evaluation_manifest, not both.")
        if evaluation_data_root is None:
            raise ValueError("evaluation_data_root is required with evaluation_manifest.")
        documents, evaluation_info = load_evaluation_documents(
            manifest_path=evaluation_manifest,
            data_root=evaluation_data_root,
        )
        evaluation_source = {
            "type": "manifest",
            "path": str(Path(evaluation_manifest).resolve()),
            "data_root": str(Path(evaluation_data_root).resolve()),
        }
    else:
        if evaluation_data_root is not None:
            raise ValueError("evaluation_data_root requires evaluation_manifest.")
        if not evaluation_data:
            raise ValueError("At least one independent evaluation file or manifest is required.")
        documents, evaluation_info = load_evaluation_documents(data_paths=evaluation_data)
        evaluation_source = {
            "type": "files",
            "paths": [str(Path(item).resolve()) for item in evaluation_data],
        }

    training_hash = sha256_file(data_path)
    for document in documents:
        if Path(document["path"]).resolve() == data_path or document["sha256"] == training_hash:
            raise ValueError(
                "Evaluation documents must be separate from the training corpus."
            )

    base_steps = int(base_training.get("max_steps", 0))
    target_steps = steps if steps is not None else base_steps
    if isinstance(target_steps, bool) or not isinstance(target_steps, int) or target_steps < 1:
        raise ValueError("Training max_steps or --steps must be a positive integer.")
    chosen_seed = seed if seed is not None else int(base_training.get("seed", 42))
    if isinstance(chosen_seed, bool) or not isinstance(chosen_seed, int):
        raise ValueError("seed must be an integer.")
    if device not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda.")
    evaluation_device = _resolved_device(device)

    destination = Path(output_dir).resolve()
    if destination.exists():
        if not destination.is_dir():
            raise ValueError(f"Output path is not a directory: {destination}")
        if any(destination.iterdir()):
            raise FileExistsError(
                f"Output directory is not empty: {destination}. Choose a new directory."
            )
    else:
        destination.mkdir(parents=True, exist_ok=False)

    input_hashes = {
        "training_data_sha256": training_hash,
        "model_config_sha256": sha256_file(model_path),
        "training_config_sha256": sha256_file(training_path),
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "token_cache_sha256": sha256_file(cache_path) if cache_path else None,
    }
    report = {
        "format_version": 1,
        "experiment": "ODIN controlled learning-rate sweep",
        "python_version": platform.python_version(),
        "torch_version": str(torch.__version__),
        "training_device": device,
        "evaluation_device": evaluation_device,
        "seed": chosen_seed,
        "target_steps": target_steps,
        "context_mode": context_mode,
        "byte_context": byte_context if context_mode == "bytes" else None,
        "inputs": {
            "data": str(data_path),
            "model_config": str(model_path),
            "training_config": str(training_path),
            "tokenizer": str(tokenizer_path),
            "token_cache": str(cache_path) if cache_path else None,
            **input_hashes,
        },
        "evaluation_dataset": {
            "source": evaluation_source,
            **evaluation_info,
            "documents": [
                {
                    "title": item["title"],
                    "path": str(Path(item["path"]).resolve()),
                    "sha256": item["sha256"],
                    "raw_bytes": item["raw_bytes"],
                }
                for item in documents
            ],
        },
        "comparison_contract": {
            "same_random_initialization_seed": chosen_seed,
            "same_training_data_and_tokenizer": True,
            "same_model_architecture_and_batch_settings": True,
            "same_optimizer_step_budget": target_steps,
            "only_learning_rate_and_proportionally_scaled_minimum_change": True,
            "first_trial_is_percentage_comparison_baseline": True,
        },
        "trials": [],
        "selection": None,
    }
    report_path = destination / "report.json"
    _write_json_atomic(report_path, report)

    for index, rate in enumerate(rates, start=1):
        trial_dir = destination / f"trial-{index:02d}"
        trial_dir.mkdir()
        trial_training_path = trial_dir / "training-config.json"
        checkpoint_path = trial_dir / "checkpoint.pt"
        metrics_path = trial_dir / "metrics.jsonl"
        trial_config = build_trial_training_config(base_training, rate, steps=steps)
        trial_config["seed"] = chosen_seed
        _write_json_atomic(trial_training_path, trial_config)

        trial = {
            "index": index,
            "status": "running",
            "learning_rate": rate,
            "min_learning_rate": trial_config["min_learning_rate"],
            "training_config": str(trial_training_path),
            "checkpoint": str(checkpoint_path),
            "metrics": str(metrics_path),
        }
        report["trials"].append(trial)
        _write_json_atomic(report_path, report)

        command = [
            sys.executable, "-m", "odin.train",
            "--data", str(data_path),
            "--model-config", str(model_path),
            "--training-config", str(trial_training_path),
            "--tokenizer", str(tokenizer_path),
            "--device", device,
            "--seed", str(chosen_seed),
            "--steps", str(target_steps),
            "--checkpoint", str(checkpoint_path),
            "--metrics", str(metrics_path),
        ]
        if cache_path is not None:
            command.extend(["--token-cache", str(cache_path)])

        try:
            completed = runner(command, check=False)
            if completed.returncode != 0:
                raise RuntimeError(
                    f"Training process exited with status {completed.returncode}."
                )
            if not checkpoint_path.is_file():
                raise FileNotFoundError("Training completed without creating its checkpoint.")
            training_metrics = _read_final_metric(metrics_path, target_steps)
            evaluation = evaluator(
                checkpoint_path,
                documents,
                device=evaluation_device,
                context_mode=context_mode,
                byte_context=byte_context,
            )
            trial.update({
                "status": "completed",
                "training_metrics": training_metrics,
                "evaluation": evaluation,
            })
        except Exception as error:
            trial.update({
                "status": "failed",
                "error": f"{type(error).__name__}: {error}",
            })
            _write_json_atomic(report_path, report)
            if not continue_on_error:
                raise RuntimeError(
                    f"Learning-rate trial {index} failed. Partial report: {report_path}"
                ) from error

        _write_json_atomic(report_path, report)

    completed_trials = [item for item in report["trials"] if item["status"] == "completed"]
    if not completed_trials:
        raise RuntimeError(f"No learning-rate trials completed. Report: {report_path}")

    baseline_bpb = completed_trials[0]["evaluation"]["aggregate_bits_per_byte"]
    for trial in completed_trials:
        trial["difference_vs_first_percent"] = (
            trial["evaluation"]["aggregate_bits_per_byte"] / baseline_bpb - 1.0
        ) * 100.0

    best = min(
        completed_trials,
        key=lambda item: item["evaluation"]["aggregate_bits_per_byte"],
    )
    report["selection"] = {
        "criterion": "Lowest aggregate bits-per-byte on the fixed independent evaluation dataset.",
        "best_trial_index": best["index"],
        "best_learning_rate": best["learning_rate"],
        "best_aggregate_bits_per_byte": best["evaluation"]["aggregate_bits_per_byte"],
        "warning": (
            "This selects among the tested candidates only. Repeat with another seed "
            "and a longer training budget before treating a small difference as robust."
        ),
    }
    _write_json_atomic(report_path, report)
    return report


def main():
    parser = argparse.ArgumentParser(
        description="Run matched ODIN learning-rate trials and rank them by held-out BPB."
    )
    parser.add_argument("--data", required=True, help="Permitted training corpus.")
    parser.add_argument("--model-config", required=True)
    parser.add_argument("--training-config", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--token-cache")
    evaluation = parser.add_mutually_exclusive_group(required=True)
    evaluation.add_argument("--evaluation-data", action="append")
    evaluation.add_argument("--evaluation-manifest")
    parser.add_argument("--evaluation-data-root")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--learning-rates",
        type=parse_learning_rates,
        default=[1e-4, 2e-4, 3e-4],
    )
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--context-mode", choices=("tokens", "bytes"), default="bytes")
    parser.add_argument("--byte-context", type=int, default=1024)
    parser.add_argument("--continue-on-error", action="store_true")
    args = parser.parse_args()

    try:
        report = run_learning_rate_sweep(
            data=args.data,
            model_config=args.model_config,
            training_config=args.training_config,
            tokenizer=args.tokenizer,
            evaluation_data=args.evaluation_data,
            evaluation_manifest=args.evaluation_manifest,
            evaluation_data_root=args.evaluation_data_root,
            output_dir=args.output_dir,
            learning_rates=args.learning_rates,
            steps=args.steps,
            seed=args.seed,
            device=args.device,
            token_cache=args.token_cache,
            context_mode=args.context_mode,
            byte_context=args.byte_context,
            continue_on_error=args.continue_on_error,
        )
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, json.JSONDecodeError) as error:
        parser.error(str(error))

    selection = report["selection"]
    print("ODIN learning-rate sweep")
    for trial in report["trials"]:
        if trial["status"] == "completed":
            evaluation_result = trial["evaluation"]
            print(
                f"trial {trial['index']}: lr={trial['learning_rate']:.3e} | "
                f"{evaluation_result['aggregate_bits_per_byte']:.6f} BPB | "
                f"{trial['training_metrics'].get('tokens_per_second', 0):.0f} tok/s"
            )
        else:
            print(f"trial {trial['index']}: lr={trial['learning_rate']:.3e} | FAILED")
    print(
        f"Best tested learning rate: {selection['best_learning_rate']:.3e} "
        f"({selection['best_aggregate_bits_per_byte']:.6f} BPB)"
    )
    print(f"Report: {Path(args.output_dir).resolve() / 'report.json'}")


if __name__ == "__main__":
    main()
