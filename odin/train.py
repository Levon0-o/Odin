import argparse
import hashlib
import json
import random
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

# Allow both supported launch styles:
#   python -m odin.train
#   python odin/train.py (including Run Module from Python IDLE)
# When executed as a file, Python otherwise places only the odin/ directory
# on sys.path, so absolute imports such as "from odin.checkpoint" fail.
if __name__ == "__main__" and not __package__:
    import sys
    from pathlib import Path as _BootstrapPath

    _project_root = str(_BootstrapPath(__file__).resolve().parent.parent)
    if _project_root not in sys.path:
        sys.path.insert(0, _project_root)

import torch

from odin.checkpoint import load_checkpoint, save_checkpoint
from odin.config import load_model_config
from odin.core.model import OdinModel
from odin.data import create_data_generator, load_and_split_data, get_batch, split_token_data
from odin.token_cache import load_token_cache
from odin.hashes import sha256_file
from odin.instruction_data import get_instruction_batch, load_instruction_dataset
from odin.metrics import append_metric
from odin.optim import build_adamw_optimizer
from odin.preflight import build_preflight_report, format_preflight_report
from odin.schedule import cosine_learning_rate
from odin.tokenizer import load_tokenizer


@torch.no_grad()
def estimate_loss(
    model, train_data, val_data, cfg, batch_size, eval_iters, device,
    train_mask=None, train_starts=None, val_mask=None, val_starts=None,
):
    """Estimate loss on held-out data, respecting assistant-only target masks."""
    was_training = model.training
    model.eval()
    results = {}
    splits = (
        ("train", train_data, train_mask, train_starts),
        ("validation", val_data, val_mask, val_starts),
    )
    for split_name, split_data, target_mask, valid_starts in splits:
        losses = []
        for _ in range(eval_iters):
            if target_mask is None:
                x, y = get_batch(split_data, batch_size, cfg.context_length, device)
                loss_mask = None
            else:
                x, y, loss_mask = get_instruction_batch(
                    split_data, target_mask, valid_starts,
                    batch_size, cfg.context_length, device,
                )
            _, loss = model(x, y, loss_mask=loss_mask)
            losses.append(loss.item())
        results[split_name] = sum(losses) / len(losses)
    model.train(was_training)
    return results


def initialize_model_weights(model, checkpoint_path, device, cfg, tokenizer_data):
    """Load ODIN weights for a new training stage while leaving optimizer state fresh."""
    checkpoint = load_checkpoint(checkpoint_path, device)
    if checkpoint.get("config") != cfg.__dict__:
        raise ValueError(
            "Initialization checkpoint model configuration differs from the current model."
        )
    if checkpoint.get("tokenizer") != tokenizer_data:
        raise ValueError(
            "Initialization checkpoint tokenizer differs from the current tokenizer."
        )
    model.load_state_dict(checkpoint["model"])
    return checkpoint


def _rng_state():
    return {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(state):
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = state.get("torch_cuda", [])
    if cuda_states and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(cuda_states)


def _checkpoint_payload(
    model, optimizer, cfg, step, seed, device, dataset_info,
    train_settings, metrics, parameter_count, run_id, tokenizer_data, scaler,
    data_generator,
):
    return {
        "model": model.state_dict(),
        "config": cfg.__dict__,
        "tokenizer": tokenizer_data,
        "training": {
            "seed": seed,
            "step": step,
            "optimizer": "AdamW",
            "optimizer_state": optimizer.state_dict(),
            "scaler_state": scaler.state_dict() if scaler is not None else None,
            "dataset": dataset_info,
            "settings": train_settings,
            "metrics": metrics,
            "parameter_count": parameter_count,
            "device": device,
            "torch_version": str(torch.__version__),
            "run_id": run_id,
            "rng_state": _rng_state(),
            # Separate from model/dropout and evaluation RNG so validation
            # sampling cannot alter the next training batch after a resume.
            "data_rng_state": (
                data_generator.get_state() if data_generator is not None else None
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Train ODIN from random initialization.")
    parser.add_argument("--steps", type=int, default=None, help="Target total step, including resumed steps.")
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument(
        "--data-format", choices=("text", "instructions"), default="text",
        help="Use plain text pretraining data or assistant-masked conversation JSONL.",
    )
    parser.add_argument("--model-config", default="config/model.json")
    parser.add_argument("--training-config", default="config/training.json")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument(
        "--token-cache",
        default=None,
        help="Optional verified disk-backed BPE token cache built from --data and --tokenizer.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--checkpoint", default="checkpoints/odin-0.pt")
    parser.add_argument("--resume", action="store_true", help="Continue this exact run from --checkpoint.")
    parser.add_argument(
        "--init-from", default=None,
        help="Initialize model weights from another ODIN checkpoint with matching config/tokenizer; starts a fresh optimizer.",
    )
    parser.add_argument("--metrics", default="runs/odin-0/metrics.jsonl")
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument(
        "--dry-run", action="store_true",
        help="validate inputs and print workload estimates without creating model weights",
    )
    args = parser.parse_args()
    if args.dry_run and args.resume:
        parser.error("--dry-run cannot be combined with --resume.")
    if args.resume and args.init_from:
        parser.error("--resume and --init-from are mutually exclusive.")

    base_cfg = load_model_config(args.model_config)
    training_config = json.loads(Path(args.training_config).read_text(encoding="utf-8"))
    target_steps = args.steps if args.steps is not None else int(training_config["max_steps"])
    if target_steps < 1:
        parser.error("--steps must be at least 1")

    seed = args.seed if args.seed is not None else int(training_config.get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    data_generator = create_data_generator(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    tokenizer = load_tokenizer(args.tokenizer)
    tokenizer_data = tokenizer.to_dict()
    tokenizer_fingerprint = hashlib.sha256(
        json.dumps(tokenizer_data, sort_keys=True).encode("utf-8")
    ).hexdigest()
    cfg = replace(base_cfg, vocab_size=tokenizer.vocab_size)

    train_target_mask = val_target_mask = None
    train_valid_starts = val_valid_starts = None
    if args.data_format == "text":
        validation_fraction = training_config.get("validation_fraction", 0.1)
        if args.token_cache:
            try:
                cached_tokens, cache_info = load_token_cache(
                    args.token_cache, args.data, tokenizer
                )
            except (FileNotFoundError, TypeError, ValueError) as error:
                parser.error(str(error))
            train_data, val_data = split_token_data(
                cached_tokens, cfg.context_length, validation_fraction
            )
            dataset_info = {
                "path": str(Path(args.data)),
                "raw_bytes": Path(args.data).stat().st_size,
                "total_tokens": len(cached_tokens),
                "train_tokens": len(train_data),
                "validation_tokens": len(val_data),
                "tokenizer_vocab_size": tokenizer.vocab_size,
                "storage_dtype": str(cached_tokens.dtype),
                "storage_mode": "memory_mapped_token_cache",
                "validation_fraction": validation_fraction,
                **cache_info,
            }
        else:
            train_data, val_data, dataset_info = load_and_split_data(
                args.data,
                tokenizer,
                cfg.context_length,
                validation_fraction,
            )
    else:
        if args.token_cache:
            parser.error("--token-cache can only be used with --data-format text.")
        (
            train_data, train_target_mask, train_valid_starts,
            val_data, val_target_mask, val_valid_starts,
            dataset_info,
        ) = load_instruction_dataset(
            args.data,
            tokenizer,
            cfg.context_length,
            training_config.get("validation_fraction", 0.1),
            seed=seed,
        )
    dataset_info["sha256"] = sha256_file(args.data)
    dataset_info["tokenizer_sha256"] = tokenizer_fingerprint
    dataset_info["data_format"] = args.data_format

    provenance_path = Path(args.data).with_suffix(Path(args.data).suffix + ".manifest.json")
    if provenance_path.is_file():
        provenance_bytes = provenance_path.read_bytes()
        dataset_info["provenance_manifest"] = json.loads(provenance_bytes.decode("utf-8"))
        dataset_info["provenance_manifest_sha256"] = hashlib.sha256(provenance_bytes).hexdigest()

    batch_size = int(training_config["batch_size"])
    learning_rate = float(training_config["learning_rate"])
    weight_decay = float(training_config["weight_decay"])
    grad_clip = float(training_config.get("grad_clip", 1.0))
    grad_accum_steps = int(training_config.get("grad_accum_steps", 1))
    warmup_steps = int(training_config.get("warmup_steps", 0))
    lr_decay_steps = int(training_config.get("lr_decay_steps", training_config["max_steps"]))
    min_learning_rate = float(
        training_config.get("min_learning_rate", learning_rate * 0.1)
    )
    if grad_accum_steps < 1:
        parser.error("grad_accum_steps must be at least 1")
    if lr_decay_steps < 1 or warmup_steps < 0 or warmup_steps >= lr_decay_steps:
        parser.error("LR schedule requires 0 <= warmup_steps < lr_decay_steps")
    if not 0.0 <= min_learning_rate <= learning_rate:
        parser.error("min_learning_rate must be between zero and learning_rate")
    eval_interval = max(1, int(training_config.get("eval_interval", 50)))
    eval_iters = max(1, int(training_config.get("eval_iters", 5)))
    save_interval = args.save_interval or eval_interval
    if save_interval < 1:
        parser.error("--save-interval must be at least 1")

    mixed_precision = bool(training_config.get("mixed_precision", False)) and device == "cuda"

    train_settings = {
        "batch_size": batch_size,
        "data_format": args.data_format,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "grad_clip": grad_clip,
        "grad_accum_steps": grad_accum_steps,
        "mixed_precision": mixed_precision,
        "lr_schedule": "linear_warmup_cosine",
        "warmup_steps": warmup_steps,
        "lr_decay_steps": lr_decay_steps,
        "min_learning_rate": min_learning_rate,
        "validation_fraction": float(training_config.get("validation_fraction", 0.1)),
    }

    print(f"ODIN device: {device}")
    print(f"Tokenizer: {type(tokenizer).__name__} ({tokenizer.vocab_size} tokens)")
    print(
        f"Effective batch: {batch_size * grad_accum_steps} "
        f"({batch_size} x {grad_accum_steps} accumulation steps)"
    )
    print(
        f"LR schedule: linear warmup {warmup_steps} steps, cosine decay "
        f"to {min_learning_rate:.2e} by step {lr_decay_steps}"
    )
    print(f"Mixed precision: {'CUDA FP16' if mixed_precision else 'disabled'}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"Dataset: {dataset_info['raw_bytes']} UTF-8 bytes -> {dataset_info['total_tokens']} tokens "
        f"(train={dataset_info['train_tokens']}, validation={dataset_info['validation_tokens']})"
    )

    preflight_report = build_preflight_report(
        cfg,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        target_steps=target_steps,
        train_tokens=int(dataset_info.get("train_tokens", len(train_data))),
        validation_tokens=int(dataset_info.get("validation_tokens", len(val_data))),
    )
    print(format_preflight_report(preflight_report))
    if train_target_mask is not None:
        padding_total = (
            int(dataset_info.get("train_padding_tokens", 0))
            + int(dataset_info.get("validation_padding_tokens", 0))
        )
        print(
            "Right-padding tokens (excluded from loss): "
            f"{padding_total:,}"
        )
        print(
            "Assistant-only targets: "
            f"train={dataset_info['train_assistant_target_tokens']:,}, "
            f"validation={dataset_info['validation_assistant_target_tokens']:,}"
        )
        print("Loss is calculated only on assistant response tokens.")
    if device == "cuda":
        try:
            free_bytes, total_bytes = torch.cuda.mem_get_info()
            print(
                "CUDA memory before model allocation: "
                f"{free_bytes / (1024 ** 3):.2f} GiB free / "
                f"{total_bytes / (1024 ** 3):.2f} GiB total"
            )
            if preflight_report.fp32_training_state_bytes > free_bytes:
                print(
                    "WARNING: even the minimum persistent FP32 training-state "
                    "estimate exceeds currently free VRAM."
                )
        except RuntimeError as error:
            print(f"CUDA memory query unavailable: {error}")

    if args.dry_run:
        print("Dry run complete. No model weights or checkpoint were created.")
        return

    model = OdinModel(cfg).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    if args.init_from:
        try:
            initialize_model_weights(
                model, args.init_from, device, cfg, tokenizer_data
            )
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        dataset_info["initialized_from_checkpoint"] = str(args.init_from)
        dataset_info["initial_checkpoint_sha256"] = sha256_file(args.init_from)
        print(f"Initialized ODIN weights from: {args.init_from}")
        print("Optimizer state is new; this is a fresh fine-tuning stage.")
    optimizer = build_adamw_optimizer(
        model, learning_rate=learning_rate, weight_decay=weight_decay
    )
    scaler = torch.cuda.amp.GradScaler() if mixed_precision else None
    start_step = 0
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    last_metrics = {}

    if args.resume:
        checkpoint = load_checkpoint(args.checkpoint, device)
        checkpoint_training = checkpoint.get("training")
        if not checkpoint_training or "optimizer_state" not in checkpoint_training:
            parser.error("Checkpoint lacks resumable optimizer metadata; start a fresh run.")
        if checkpoint.get("config") != cfg.__dict__:
            parser.error("Model configuration or tokenizer vocabulary differs from checkpoint.")
        old_dataset = checkpoint_training.get("dataset", {})
        for provenance_key in (
            "initialized_from_checkpoint",
            "initial_checkpoint_sha256",
        ):
            if provenance_key in old_dataset:
                dataset_info[provenance_key] = old_dataset[provenance_key]
        if old_dataset.get("sha256") != dataset_info["sha256"]:
            parser.error("Training dataset changed since the checkpoint was created.")
        if old_dataset.get("tokenizer_sha256") != tokenizer_fingerprint:
            parser.error("Tokenizer changed since the checkpoint was created.")
        if old_dataset.get("token_cache_sha256") != dataset_info.get("token_cache_sha256"):
            parser.error("Token cache differs from the checkpoint; rebuild or select the original cache.")
        if old_dataset.get("provenance_manifest_sha256") != dataset_info.get("provenance_manifest_sha256"):
            parser.error("Dataset provenance manifest changed since the checkpoint was created.")
        if checkpoint_training.get("settings") != train_settings:
            parser.error("Training settings differ from the checkpoint.")
        if int(checkpoint_training.get("seed", seed)) != seed:
            parser.error("Seed differs from the checkpoint.")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint_training["optimizer_state"])
        if scaler is not None:
            scaler_state = checkpoint_training.get("scaler_state")
            if not scaler_state:
                parser.error("Checkpoint lacks CUDA GradScaler state; start a fresh run.")
            scaler.load_state_dict(scaler_state)
        start_step = int(checkpoint_training["step"])
        run_id = checkpoint_training.get("run_id", run_id)
        last_metrics = checkpoint_training.get("metrics", {})
        _restore_rng_state(checkpoint_training["rng_state"])
        saved_data_rng_state = checkpoint_training.get("data_rng_state")
        if saved_data_rng_state is not None:
            data_generator.set_state(saved_data_rng_state.cpu())
        else:
            # Backward compatibility: checkpoints created before the dedicated
            # sampler RNG consumed the global torch RNG for training batches.
            # Keep using that legacy stream so the next batch remains reproducible.
            data_generator = None
        print(f"Resuming run {run_id} at step {start_step}")

    if target_steps <= start_step:
        parser.error(
            f"Target steps ({target_steps}) must be greater than checkpoint step ({start_step})."
        )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    started_at = time.perf_counter()
    for step in range(start_step + 1, target_steps + 1):
        model.train()
        current_learning_rate = cosine_learning_rate(
            step,
            learning_rate,
            min_learning_rate,
            warmup_steps,
            lr_decay_steps,
        )
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_learning_rate

        optimizer.zero_grad(set_to_none=True)
        microbatches = []
        supervised_targets_per_update = 0
        for _ in range(grad_accum_steps):
            if train_target_mask is None:
                x, y = get_batch(
                    train_data, batch_size, cfg.context_length, device,
                    generator=data_generator,
                )
                loss_mask = None
                supervised_targets = y.numel()
            else:
                x, y, loss_mask = get_instruction_batch(
                    train_data, train_target_mask, train_valid_starts,
                    batch_size, cfg.context_length, device,
                    generator=data_generator,
                )
                supervised_targets = int(loss_mask.sum().item())
            microbatches.append((x, y, loss_mask, supervised_targets))
            supervised_targets_per_update += supervised_targets

        accumulated_loss = torch.zeros((), device=device)
        for x, y, loss_mask, supervised_targets in microbatches:
            # Weight each microbatch by its supervised-token count so the
            # accumulated gradient equals one mean over the whole optimizer batch.
            loss_weight = supervised_targets / supervised_targets_per_update
            if scaler is not None:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _, microbatch_loss = model(x, y, loss_mask=loss_mask)
                scaler.scale(microbatch_loss * loss_weight).backward()
            else:
                _, microbatch_loss = model(x, y, loss_mask=loss_mask)
                (microbatch_loss * loss_weight).backward()
            accumulated_loss += microbatch_loss.detach() * loss_weight

        if scaler is not None:
            scaler.unscale_(optimizer)
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()

        should_evaluate = step == start_step + 1 or step % eval_interval == 0 or step == target_steps
        if should_evaluate:
            last_metrics = estimate_loss(
                model, train_data, val_data, cfg, batch_size, eval_iters, device,
                train_mask=train_target_mask,
                train_starts=train_valid_starts,
                val_mask=val_target_mask,
                val_starts=val_valid_starts,
            )
            elapsed = max(time.perf_counter() - started_at, 1e-9)
            session_steps = step - start_step
            session_tokens_seen = (
                session_steps * batch_size * grad_accum_steps * cfg.context_length
            )
            total_tokens_seen = (
                step * batch_size * grad_accum_steps * cfg.context_length
            )
            tokens_per_second = session_tokens_seen / elapsed
            steps_per_second = session_steps / elapsed
            peak_cuda_memory_mb = (
                torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                if device == "cuda"
                else None
            )
            append_metric(args.metrics, {
                "run_id": run_id,
                "step": step,
                "train_loss": last_metrics["train"],
                "validation_loss": last_metrics["validation"],
                "microbatch_train_loss": float(accumulated_loss.detach().cpu()),
                "data_format": args.data_format,
                "supervised_targets_per_optimizer_step": supervised_targets_per_update,
                "learning_rate": current_learning_rate,
                "gradient_norm": float(gradient_norm.detach().cpu()),
                "mixed_precision": mixed_precision,
                "session_tokens_seen": session_tokens_seen,
                "total_tokens_seen": total_tokens_seen,
                "tokens_per_second": tokens_per_second,
                "steps_per_second": steps_per_second,
                "peak_cuda_memory_mb": peak_cuda_memory_mb,
                "elapsed_seconds": round(elapsed, 3),
            })
            print(
                f"step {step:>5}/{target_steps} | "
                f"lr {current_learning_rate:.2e} | "
                f"{tokens_per_second:.0f} tok/s | "
                f"train {last_metrics['train']:.4f} | "
                f"validation {last_metrics['validation']:.4f}"
            )

        if step % save_interval == 0 or step == target_steps:
            payload = _checkpoint_payload(
                model, optimizer, cfg, step, seed, device, dataset_info,
                train_settings, last_metrics, parameter_count, run_id, tokenizer_data, scaler,
                data_generator,
            )
            save_checkpoint(args.checkpoint, payload)
            print(f"Checkpoint saved at step {step}: {args.checkpoint}")

    print(f"Parameters: {parameter_count:,}")
    print(f"Final train loss: {last_metrics.get('train', float('nan')):.4f}")
    print(f"Final validation loss: {last_metrics.get('validation', float('nan')):.4f}")
    print(f"Experiment log: {args.metrics}")


if __name__ == "__main__":
    main()
