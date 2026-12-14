import json
import sys
from pathlib import Path


def main():
    destination = Path(sys.argv[1] if len(sys.argv) > 1 else "build")
    destination.mkdir(parents=True, exist_ok=True)
    config = {
        "vocab_size": 256,
        "context_length": 16,
        "d_model": 16,
        "n_heads": 4,
        "n_layers": 1,
        "dropout": 0.0,
        "rope_theta": 10000.0,
    }
    (destination / "benchmark-model.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
