import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ModelConfig:
    vocab_size: int = 256
    context_length: int = 128
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    dropout: float = 0.1
    rope_theta: float = 10000.0

    def __post_init__(self):
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2.")
        if self.context_length < 1:
            raise ValueError("context_length must be positive.")
        if self.d_model < 1:
            raise ValueError("d_model must be positive.")
        if self.n_heads < 1:
            raise ValueError("n_heads must be positive.")
        if self.n_layers < 1:
            raise ValueError("n_layers must be positive.")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads.")
        if (self.d_model // self.n_heads) % 2 != 0:
            raise ValueError("attention head dimension must be even for rotary embeddings.")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in the range [0, 1).")
        if self.rope_theta <= 0.0:
            raise ValueError("rope_theta must be positive.")


def load_model_config(path: str | Path = "config/model.json") -> ModelConfig:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return ModelConfig(**data)
