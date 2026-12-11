import json
from pathlib import Path
from dataclasses import dataclass

@dataclass
class ModelConfig:
    vocab_size: int = 256
    context_length: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1

def load_model_config(path: str | Path = "config/model.json") -> ModelConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ModelConfig(**data)
