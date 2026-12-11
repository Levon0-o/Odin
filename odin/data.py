from pathlib import Path

import torch


def split_token_data(tokens, context_length, validation_fraction=0.1):
    """Split a token stream chronologically, keeping validation at the end."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    minimum = context_length + 1
    if len(tokens) < minimum * 2:
        raise ValueError(
            f"Need at least {minimum * 2} tokens to create train and validation splits; "
            f"received {len(tokens)}."
        )

    validation_size = max(minimum, int(round(len(tokens) * validation_fraction)))
    validation_size = min(validation_size, len(tokens) - minimum)
    split_at = len(tokens) - validation_size
    return tokens[:split_at], tokens[split_at:]


def load_and_split_data(path, tokenizer, context_length, validation_fraction=0.1):
    source = Path(path)
    raw_bytes = source.read_bytes()
    text = raw_bytes.decode("utf-8")
    encoded = tokenizer.encode(text)
    tokens = torch.tensor(encoded, dtype=torch.long)
    train_data, val_data = split_token_data(tokens, context_length, validation_fraction)
    info = {
        "path": str(source),
        "raw_bytes": len(raw_bytes),
        "total_tokens": len(encoded),
        "train_tokens": len(train_data),
        "validation_tokens": len(val_data),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "validation_fraction": validation_fraction,
    }
    return train_data, val_data, info


def get_batch(data, batch_size, context_length, device):
    """Sample aligned input/next-token target sequences."""
    max_start = len(data) - context_length - 1
    if max_start < 0:
        raise ValueError(
            f"Dataset has {len(data)} tokens; need at least {context_length + 1}."
        )
    starts = torch.randint(0, max_start + 1, (batch_size,))
    x = torch.stack([data[i:i + context_length] for i in starts.tolist()])
    y = torch.stack([data[i + 1:i + context_length + 1] for i in starts.tolist()])
    return x.to(device), y.to(device)
