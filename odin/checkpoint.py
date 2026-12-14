from pathlib import Path

import torch


def save_checkpoint(path, payload):
    """Write a checkpoint atomically so an interrupted save cannot corrupt it."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(destination)


def load_checkpoint(path, device="cpu"):
    """Load a checkpoint containing tensors and primitive metadata only."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {source}")
    return torch.load(source, map_location=device, weights_only=True)
