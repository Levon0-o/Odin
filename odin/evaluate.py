import argparse
import hashlib
import math
from pathlib import Path

import torch

from odin.checkpoint import load_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.tokenizer import ByteTokenizer, tokenizer_from_dict


@torch.no_grad()
def evaluate_tokens(model, tokens, context_length, device="cpu"):
    """Compute next-token NLL over a held-out token stream without training."""
    if tokens.ndim != 1:
        raise ValueError("Evaluation tokens must be a one-dimensional tensor.")
    if len(tokens) < 2:
        raise ValueError("Held-out text must contain at least two tokens.")

    model.eval()
    total_loss = 0.0
    prediction_count = 0

    # Non-overlapping windows evaluate every adjacent-token prediction once.
    # Context is reset between windows, making the metric deterministic and bounded.
    for start in range(0, len(tokens) - 1, context_length):
        end = min(start + context_length, len(tokens) - 1)
        inputs = tokens[start:end].unsqueeze(0).to(device)
        targets = tokens[start + 1:end + 1].unsqueeze(0).to(device)
        _, loss = model(inputs, targets)
        count = targets.numel()
        total_loss += loss.item() * count
        prediction_count += count

    mean_loss = total_loss / prediction_count
    return {
        "tokens": len(tokens),
        "predictions": prediction_count,
        "loss": mean_loss,
        "perplexity": math.exp(mean_loss),
        "bits_per_token": mean_loss / math.log(2.0),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate an ODIN checkpoint on a separate held-out text file."
    )
    parser.add_argument("--checkpoint", default="checkpoints/odin-0.pt")
    parser.add_argument("--data", required=True, help="Separate held-out UTF-8 text file.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    data_path = Path(args.data)
    if not checkpoint_path.is_file():
        parser.error(f"Checkpoint not found: {checkpoint_path}")
    if not data_path.is_file():
        parser.error(f"Held-out text file not found: {data_path}")

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is not available.")
    device = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )

    checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = ModelConfig(**checkpoint["config"])
    tokenizer_data = checkpoint.get("tokenizer")
    tokenizer = tokenizer_from_dict(tokenizer_data) if tokenizer_data else ByteTokenizer()

    raw = data_path.read_bytes()
    text = raw.decode("utf-8")
    token_ids = tokenizer.encode(text)
    tokens = torch.tensor(token_ids, dtype=torch.long)

    if not token_ids:
        parser.error("Held-out text is empty.")
    if min(token_ids) < 0 or max(token_ids) >= cfg.vocab_size:
        parser.error("Held-out text contains token IDs outside the checkpoint vocabulary.")

    model = OdinModel(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    results = evaluate_tokens(model, tokens, cfg.context_length, device)

    print(f"ODIN checkpoint: {checkpoint_path}")
    print(f"Evaluation file: {data_path}")
    print(f"Evaluation SHA-256: {hashlib.sha256(raw).hexdigest()}")
    print(f"Device: {device}")
    print(f"Tokenizer: {type(tokenizer).__name__} ({tokenizer.vocab_size} tokens)")
    print(f"Tokens: {results['tokens']:,}")
    print(f"Predictions: {results['predictions']:,}")
    print(f"Cross-entropy loss: {results['loss']:.4f}")
    print(f"Perplexity: {results['perplexity']:.4f}")
    print(f"Bits per token: {results['bits_per_token']:.4f}")
    print("Use text that was not included in the model's training corpus for a valid held-out score.")


if __name__ == "__main__":
    main()
