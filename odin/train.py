import argparse
import json
import random
from pathlib import Path

import torch

from odin.config import load_model_config
from odin.core.model import OdinModel
from odin.data import load_and_split_data, get_batch
from odin.tokenizer import ByteTokenizer


@torch.no_grad()
def estimate_loss(model, train_data, val_data, cfg, batch_size, eval_iters, device):
    """Estimate mean next-token loss on separate training and validation samples."""
    was_training = model.training
    model.eval()
    results = {}
    for split_name, split_data in (("train", train_data), ("validation", val_data)):
        losses = []
        for _ in range(eval_iters):
            x, y = get_batch(split_data, batch_size, cfg.context_length, device)
            _, loss = model(x, y)
            losses.append(loss.item())
        results[split_name] = sum(losses) / len(losses)
    model.train(was_training)
    return results


def main():
    parser = argparse.ArgumentParser(description="Train ODIN from random initialization.")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--model-config", default="config/model.json")
    parser.add_argument("--training-config", default="config/training.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_model_config(args.model_config)
    train_cfg = json.loads(Path(args.training_config).read_text(encoding="utf-8"))
    steps = args.steps if args.steps is not None else train_cfg["max_steps"]
    if steps < 1:
        parser.error("--steps must be at least 1")

    seed = args.seed if args.seed is not None else train_cfg.get("seed", 42)
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    tokenizer = ByteTokenizer()
    train_data, val_data, dataset_info = load_and_split_data(
        args.data,
        tokenizer,
        cfg.context_length,
        train_cfg.get("validation_fraction", 0.1),
    )

    print(f"ODIN device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(
        f"Dataset: {dataset_info['total_bytes']} bytes "
        f"(train={dataset_info['train_bytes']}, validation={dataset_info['validation_bytes']})"
    )

    model = OdinModel(cfg).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    eval_interval = max(1, int(train_cfg.get("eval_interval", 50)))
    eval_iters = max(1, int(train_cfg.get("eval_iters", 5)))
    batch_size = int(train_cfg["batch_size"])
    grad_clip = float(train_cfg.get("grad_clip", 1.0))
    metrics = {}

    for step in range(1, steps + 1):
        model.train()
        x, y = get_batch(train_data, batch_size, cfg.context_length, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        if step == 1 or step % eval_interval == 0 or step == steps:
            metrics = estimate_loss(
                model, train_data, val_data, cfg, batch_size, eval_iters, device
            )
            print(
                f"step {step:>5}/{steps} | "
                f"train loss {metrics['train']:.4f} | "
                f"validation loss {metrics['validation']:.4f}"
            )

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "odin-0.pt"
    checkpoint = {
        "model": model.state_dict(),
        "config": cfg.__dict__,
        "training": {
            "seed": seed,
            "steps": steps,
            "optimizer": "AdamW",
            "optimizer_state": optimizer.state_dict(),
            "dataset": dataset_info,
            "metrics": metrics,
            "parameter_count": parameter_count,
            "device": device,
            "torch_version": str(torch.__version__),
        },
    }
    torch.save(checkpoint, checkpoint_path)
    print(f"Parameters: {parameter_count:,}")
    print(f"Final train loss: {metrics['train']:.4f}")
    print(f"Final validation loss: {metrics['validation']:.4f}")
    print(f"Saved checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
