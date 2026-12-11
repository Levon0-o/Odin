import argparse
from pathlib import Path
import torch

from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.tokenizer import ByteTokenizer

def main():
    parser = argparse.ArgumentParser(description="Generate text with a trained ODIN checkpoint.")
    parser.add_argument("--checkpoint", default="checkpoints/odin-0.pt")
    parser.add_argument("--prompt", default="ODIN")
    parser.add_argument("--tokens", type=int, default=120)
    args = parser.parse_args()

    path = Path(args.checkpoint)
    if not path.exists():
        raise SystemExit("Checkpoint not found. Train ODIN first with: python -m odin.train")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    cfg = ModelConfig(**checkpoint["config"])
    model = OdinModel(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(args.prompt) or [32]
    idx = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    output = model.generate(idx, max_new_tokens=args.tokens)
    print(tokenizer.decode(output[0].tolist()))

if __name__ == "__main__":
    main()
