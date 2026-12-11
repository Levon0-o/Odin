import argparse
import json
from pathlib import Path
import torch

from odin.config import load_model_config
from odin.core.model import OdinModel
from odin.tokenizer import ByteTokenizer

def get_batch(data, batch_size, context_length, device):
    max_start = len(data) - context_length - 1
    if max_start <= 0:
        raise ValueError("Training text is too short for the configured context length.")
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i:i + context_length] for i in starts.tolist()])
    y = torch.stack([data[i + 1:i + context_length + 1] for i in starts.tolist()])
    return x.to(device), y.to(device)

def main():
    parser = argparse.ArgumentParser(description="Train ODIN from random initialization.")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--data", default="data/train.txt")
    parser.add_argument("--model-config", default="config/model.json")
    parser.add_argument("--training-config", default="config/training.json")
    args = parser.parse_args()

    torch.manual_seed(42)
    cfg = load_model_config(args.model_config)
    train_cfg = json.loads(Path(args.training_config).read_text(encoding="utf-8"))
    steps = args.steps or train_cfg["max_steps"]

    text = Path(args.data).read_text(encoding="utf-8")
    tokenizer = ByteTokenizer()
    encoded = tokenizer.encode(text)
    data = torch.tensor(encoded, dtype=torch.long)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"ODIN device: {device}")
    if device == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = OdinModel(cfg).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
    )

    model.train()
    for step in range(1, steps + 1):
        x, y = get_batch(data, train_cfg["batch_size"], cfg.context_length, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % train_cfg["eval_interval"] == 0 or step == steps:
            print(f"step {step:>5}/{steps} | loss {loss.item():.4f}")

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(exist_ok=True)
    checkpoint_path = checkpoint_dir / "odin-0.pt"
    torch.save({"model": model.state_dict(), "config": cfg.__dict__}, checkpoint_path)
    print(f"Saved checkpoint: {checkpoint_path}")

if __name__ == "__main__":
    main()
