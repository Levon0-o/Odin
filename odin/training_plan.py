"""Build a reproducible training budget from a verified shard dataset and hardware profile."""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

from odin.config import load_model_config
from odin.hashes import sha256_file
from odin.preflight import estimate_parameter_count
from odin.sharded_data import load_sharded_token_splits, tokenizer_fingerprint
from odin.tokenizer import load_tokenizer


def calculate_training_plan(
    profile_report,
    *,
    train_tokens,
    target_steps=None,
    target_tokens=None,
    target_epochs=None,
):
    """Estimate optimizer steps, equivalent token passes, and elapsed time."""
    choices = [
        target_steps is not None,
        target_tokens is not None,
        target_epochs is not None,
    ]
    if sum(choices) != 1:
        raise ValueError("Specify exactly one of target_steps, target_tokens, or target_epochs.")
    if isinstance(train_tokens, bool) or not isinstance(train_tokens, int) or train_tokens < 1:
        raise ValueError("train_tokens must be a positive integer.")

    profile = profile_report.get("profile")
    batch = profile_report.get("batch")
    model = profile_report.get("model")
    if not isinstance(profile, dict) or not isinstance(batch, dict) or not isinstance(model, dict):
        raise ValueError("Profile report is missing model, batch, or timing metadata.")

    micro_batch = batch.get("micro_batch_size")
    accumulation = batch.get("gradient_accumulation_steps")
    context_length = model.get("context_length")
    tokens_per_step = batch.get("tokens_per_optimizer_step")
    for name, value in (
        ("micro_batch_size", micro_batch),
        ("gradient_accumulation_steps", accumulation),
        ("context_length", context_length),
        ("tokens_per_optimizer_step", tokens_per_step),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"Profile field {name} must be a positive integer.")
    expected_tokens_per_step = micro_batch * accumulation * context_length
    if tokens_per_step != expected_tokens_per_step:
        raise ValueError("Profile tokens_per_optimizer_step is inconsistent with its batch and context settings.")

    median_step_seconds = profile.get("median_step_seconds")
    p95_step_seconds = profile.get("p95_step_seconds")
    for name, value in (
        ("median_step_seconds", median_step_seconds),
        ("p95_step_seconds", p95_step_seconds),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"Profile field {name} must be a finite positive number.")
    if p95_step_seconds < median_step_seconds:
        raise ValueError("Profile p95_step_seconds cannot be lower than its median.")

    if target_steps is not None:
        if isinstance(target_steps, bool) or not isinstance(target_steps, int) or target_steps < 1:
            raise ValueError("target_steps must be a positive integer.")
        steps = target_steps
        requested_tokens = None
        requested_epochs = None
    elif target_tokens is not None:
        if isinstance(target_tokens, bool) or not isinstance(target_tokens, int) or target_tokens < 1:
            raise ValueError("target_tokens must be a positive integer.")
        requested_tokens = target_tokens
        requested_epochs = None
        steps = math.ceil(target_tokens / tokens_per_step)
    else:
        if (
            isinstance(target_epochs, bool)
            or not isinstance(target_epochs, (int, float))
            or not math.isfinite(target_epochs)
            or target_epochs <= 0
        ):
            raise ValueError("target_epochs must be a finite positive number.")
        requested_epochs = float(target_epochs)
        requested_tokens = math.ceil(train_tokens * requested_epochs)
        steps = math.ceil(requested_tokens / tokens_per_step)

    planned_tokens = steps * tokens_per_step
    return {
        "target_steps": steps,
        "tokens_per_optimizer_step": tokens_per_step,
        "planned_token_presentations": planned_tokens,
        "requested_token_presentations": requested_tokens,
        "requested_equivalent_train_token_passes": requested_epochs,
        "equivalent_train_token_passes": planned_tokens / train_tokens,
        "median_step_seconds": float(median_step_seconds),
        "p95_step_seconds": float(p95_step_seconds),
        "estimated_median_duration_seconds": steps * float(median_step_seconds),
        "estimated_p95_duration_seconds": steps * float(p95_step_seconds),
        "estimated_median_duration_hours": (
            steps * float(median_step_seconds) / 3600.0
        ),
        "estimated_p95_duration_hours": (
            steps * float(p95_step_seconds) / 3600.0
        ),
    }


def build_training_config(base_config, profile_report, plan, validation_fraction):
    """Create a fresh-run training config matching the measured profile."""
    if not isinstance(base_config, dict):
        raise ValueError("Base training config must be a JSON object.")
    if not isinstance(profile_report, dict) or not isinstance(plan, dict):
        raise ValueError("Profile report and training plan must be JSON objects.")
    profile = profile_report.get("profile")
    batch = profile_report.get("batch")
    if not isinstance(profile, dict) or not isinstance(batch, dict):
        raise ValueError("Profile report is missing profile or batch metadata.")

    if (
        isinstance(validation_fraction, bool)
        or not isinstance(validation_fraction, (int, float))
        or not math.isfinite(validation_fraction)
        or not 0.0 < validation_fraction < 1.0
    ):
        raise ValueError("validation_fraction must be finite and between zero and one.")

    micro_batch = batch.get("micro_batch_size")
    accumulation = batch.get("gradient_accumulation_steps")
    target_steps = plan.get("target_steps")
    for name, value in (
        ("micro_batch_size", micro_batch),
        ("gradient_accumulation_steps", accumulation),
        ("target_steps", target_steps),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    learning_rate = profile.get("learning_rate")
    weight_decay = profile.get("weight_decay")
    grad_clip = profile.get("gradient_clip")
    for name, value in (
        ("learning_rate", learning_rate),
        ("weight_decay", weight_decay),
        ("gradient_clip", grad_clip),
    ):
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(f"Profile {name} must be a finite number.")
    if learning_rate <= 0 or weight_decay < 0 or grad_clip <= 0:
        raise ValueError("Profile learning_rate and gradient_clip must be positive; weight_decay cannot be negative.")

    mixed_precision = profile_report.get("mixed_precision", False)
    bfloat16 = profile_report.get("bfloat16", False)
    activation_checkpointing = profile_report.get("activation_checkpointing", False)
    if not isinstance(mixed_precision, bool):
        raise ValueError("Profile mixed_precision must be a boolean.")
    if not isinstance(bfloat16, bool):
        raise ValueError("Profile bfloat16 must be a boolean.")
    if mixed_precision and bfloat16:
        raise ValueError("Profile cannot enable FP16 and BF16 together.")
    if bfloat16 and profile_report.get("device") != "cuda":
        raise ValueError("BF16 is only valid for a CUDA profile.")
    if not isinstance(activation_checkpointing, bool):
        raise ValueError("Profile activation_checkpointing must be a boolean.")
    if mixed_precision and profile_report.get("device") != "cuda":
        raise ValueError("Mixed precision is only valid for a CUDA profile.")
    expected_precision_mode = (
        "bf16" if bfloat16 else "fp16" if mixed_precision else "fp32"
    )
    reported_precision_mode = profile_report.get("precision_mode")
    if (
        reported_precision_mode is not None
        and reported_precision_mode != expected_precision_mode
    ):
        raise ValueError(
            "Profile precision_mode does not match its FP16/BF16 settings."
        )

    result = dict(base_config)
    min_learning_rate = float(result.get("min_learning_rate", learning_rate * 0.1))
    if not math.isfinite(min_learning_rate) or min_learning_rate < 0:
        raise ValueError("Base min_learning_rate must be finite and non-negative.")
    result.update({
        "batch_size": micro_batch,
        "grad_accum_steps": accumulation,
        "mixed_precision": mixed_precision,
        "bfloat16": bfloat16,
        "activation_checkpointing": activation_checkpointing,
        "learning_rate": float(learning_rate),
        "min_learning_rate": min(min_learning_rate, learning_rate),
        "weight_decay": float(weight_decay),
        "grad_clip": float(grad_clip),
        "max_steps": target_steps,
        "lr_decay_steps": target_steps,
        "validation_fraction": float(validation_fraction),
    })
    warmup = result.get("warmup_steps", 0)
    if isinstance(warmup, bool) or not isinstance(warmup, int) or warmup < 0:
        raise ValueError("Base warmup_steps must be a non-negative integer.")
    result["warmup_steps"] = min(warmup, max(0, target_steps - 1))
    return result


def _write_json_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def _powershell_quote(value):
    return "'" + str(value).replace("'", "''") + "'"


def main():
    parser = argparse.ArgumentParser(
        description="Estimate ODIN training steps and runtime from a hardware profile and verified token shards."
    )
    parser.add_argument("--profile", required=True, help="JSON report written by odin.profile.")
    parser.add_argument("--dataset", required=True, help="P4 token-shard manifest.")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--model-config", default="config/model.json")
    parser.add_argument("--training-config", default="config/training.json")
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--target-steps", type=int)
    target.add_argument("--target-tokens", type=int)
    target.add_argument("--target-epochs", type=float)
    parser.add_argument("--output", default="runs/training-plan.json")
    parser.add_argument("--training-config-output", default="runs/training-plan-config.json")
    parser.add_argument("--checkpoint", default="checkpoints/odin-pretrain.pt")
    parser.add_argument("--metrics", default="runs/odin-pretrain/metrics.jsonl")
    args = parser.parse_args()

    profile_path = Path(args.profile).resolve()
    dataset_path = Path(args.dataset).resolve()
    tokenizer_path = Path(args.tokenizer).resolve()
    model_config_path = Path(args.model_config).resolve()
    base_training_config_path = Path(args.training_config).resolve()
    plan_output = Path(args.output).resolve()
    config_output = Path(args.training_config_output).resolve()

    if plan_output == config_output:
        parser.error("--output and --training-config-output must be different files.")

    protected = {
        profile_path,
        dataset_path,
        tokenizer_path,
        model_config_path,
        base_training_config_path,
        Path(args.checkpoint).resolve(),
        Path(args.metrics).resolve(),
    }
    checkpoint_path = Path(args.checkpoint).resolve()
    metrics_path = Path(args.metrics).resolve()
    if checkpoint_path == metrics_path:
        parser.error("--checkpoint and --metrics must be different files.")
    if plan_output in protected or config_output in protected:
        parser.error("Plan outputs must not overwrite the profile, dataset, tokenizer, configs, checkpoint, or metrics.")

    try:
        profile_report = json.loads(profile_path.read_text(encoding="utf-8"))
        if not isinstance(profile_report, dict):
            raise ValueError("Profile report must be a JSON object.")
        profile_dataset = profile_report.get("dataset")
        if not isinstance(profile_dataset, dict):
            raise ValueError("Profile report is missing dataset metadata.")
        if profile_dataset.get("format") != "shards":
            raise ValueError("Training plans currently require a profile created from sharded data.")
        base_training_config = json.loads(
            base_training_config_path.read_text(encoding="utf-8")
        )
        tokenizer = load_tokenizer(tokenizer_path)
        model_base = load_model_config(model_config_path)
        if profile_report.get("device") not in ("cpu", "cuda"):
            raise ValueError("Profile report has an invalid device.")
        model = profile_report.get("model")
        if not isinstance(model, dict):
            raise ValueError("Profile report is missing model metadata.")
        if model.get("vocab_size") != tokenizer.vocab_size:
            raise ValueError("Profile vocabulary size does not match the active tokenizer.")
        if (
            profile_dataset.get("tokenizer_sha256")
            != tokenizer_fingerprint(tokenizer)
        ):
            raise ValueError("Profile tokenizer fingerprint does not match the active tokenizer.")

        config = replace(model_base, vocab_size=tokenizer.vocab_size)
        observed_model = {
            "vocab_size": config.vocab_size,
            "context_length": config.context_length,
            "d_model": config.d_model,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "dropout": config.dropout,
        }
        for key, value in observed_model.items():
            if model.get(key) != value:
                raise ValueError(f"Profile model {key} does not match --model-config.")
        if model.get("parameter_count") != estimate_parameter_count(config):
            raise ValueError("Profile model parameter count is inconsistent with --model-config.")

        train_data, _validation_data, dataset_info = load_sharded_token_splits(
            dataset_path,
            tokenizer,
            int(model["context_length"]),
        )
        current_dataset_sha256 = sha256_file(dataset_path)
        if profile_dataset.get("sha256") != current_dataset_sha256:
            raise ValueError("Profile was generated from a different shard manifest.")
        if (
            int(profile_dataset.get("train_tokens", -1))
            != int(dataset_info["train_tokens"])
            or int(profile_dataset.get("validation_tokens", -1))
            != int(dataset_info["validation_tokens"])
        ):
            raise ValueError("Profile dataset token counts do not match the current shard manifest.")

        plan = calculate_training_plan(
            profile_report,
            train_tokens=int(dataset_info["train_tokens"]),
            target_steps=args.target_steps,
            target_tokens=args.target_tokens,
            target_epochs=args.target_epochs,
        )
        training_config = build_training_config(
            base_training_config,
            profile_report,
            plan,
            validation_fraction=float(dataset_info["validation_fraction"]),
        )
        shard_manifest = json.loads(dataset_path.read_text(encoding="utf-8"))
        shard_paths = {
            (dataset_path.parent / record["path"]).resolve()
            for record in shard_manifest.get("shards", [])
            if isinstance(record, dict) and isinstance(record.get("path"), str)
        }
        if (
            plan_output in shard_paths or config_output in shard_paths
            or checkpoint_path in shard_paths or metrics_path in shard_paths
        ):
            raise ValueError("Plan outputs and training outputs must not overwrite token shard files.")
        if checkpoint_path in {profile_path, dataset_path, tokenizer_path, model_config_path, base_training_config_path}:
            raise ValueError("--checkpoint must not overwrite an input file.")
        if metrics_path in {profile_path, dataset_path, tokenizer_path, model_config_path, base_training_config_path}:
            raise ValueError("--metrics must not overwrite an input file.")

        device = profile_report["device"]
        train_command = " ".join([
            "python -m odin.train",
            "--data", _powershell_quote(dataset_path),
            "--data-format", "shards",
            "--model-config", _powershell_quote(model_config_path),
            "--training-config", _powershell_quote(config_output),
            "--tokenizer", _powershell_quote(tokenizer_path),
            "--steps", str(plan["target_steps"]),
            "--device", device,
            "--checkpoint", _powershell_quote(checkpoint_path),
            "--metrics", _powershell_quote(metrics_path),
        ])
        result = {
            "format_version": 1,
            "profile_path": str(profile_path),
            "profile_sha256": sha256_file(profile_path),
            "dataset_path": str(dataset_path),
            "dataset_sha256": current_dataset_sha256,
            "tokenizer_sha256": tokenizer_fingerprint(tokenizer),
            "device": device,
            "hardware": profile_report.get("hardware"),
            "memory": profile_report.get("memory"),
            "profile_measurement": {
                "measurement_steps": profile_report["profile"].get("measurement_steps"),
                "median_step_seconds": plan["median_step_seconds"],
                "p95_step_seconds": plan["p95_step_seconds"],
                "median_tokens_per_second": profile_report["profile"].get("median_tokens_per_second"),
                "mixed_precision": profile_report.get("mixed_precision", False),
                "bfloat16": profile_report.get("bfloat16", False),
                "precision_mode": ("bf16" if training_config["bfloat16"] else "fp16" if training_config["mixed_precision"] else "fp32"),
                "activation_checkpointing": profile_report.get("activation_checkpointing", False),
            },
            "model": model,
            "dataset": {
                "train_tokens": int(dataset_info["train_tokens"]),
                "validation_tokens": int(dataset_info["validation_tokens"]),
                "train_shards": int(dataset_info["train_shards"]),
                "validation_shards": int(dataset_info["validation_shards"]),
                "validation_fraction": float(dataset_info["validation_fraction"]),
            },
            "plan": plan,
            "training_config_output": str(config_output),
            "training_config": training_config,
            "checkpoint_output": str(checkpoint_path),
            "metrics_output": str(metrics_path),
            "training_command_powershell": train_command,
            "limitations": [
                "Runtime estimates extrapolate a short profile and exclude validation, checkpoint serialization, startup, and downtime.",
                "Equivalent train-token passes measure expected random-window exposure, not a deterministic one-pass traversal of every token.",
                "This plan estimates compute budget only; it does not predict model quality, convergence, or useful language capability.",
                "The planned run starts from random initialization unless the training command is deliberately changed to use an ODIN initialization checkpoint.",
            ],
        }
        _write_json_atomic(config_output, training_config)
        _write_json_atomic(plan_output, result)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Training plan: {plan_output}")
    print(f"Matching training config: {config_output}")
    print(f"Target steps: {plan['target_steps']:,}")
    print(
        f"Equivalent train-token passes: "
        f"{plan['equivalent_train_token_passes']:.2f}"
    )
    print(
        "Estimated runtime at median / p95: "
        f"{plan['estimated_median_duration_hours']:.2f} h / "
        f"{plan['estimated_p95_duration_hours']:.2f} h"
    )
    print("No training run was started and no checkpoint was created.")


if __name__ == "__main__":
    main()
