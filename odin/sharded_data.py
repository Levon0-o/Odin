"""Memory-mapped, hash-verified token shards for large ODIN training corpora."""

import hashlib
import json
import sys
from pathlib import Path

import torch

from odin.hashes import sha256_file
from odin.tokenizer import ByteBPETokenizer, ByteTokenizer


def tokenizer_fingerprint(tokenizer):
    payload = json.dumps(tokenizer.to_dict(), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ShardedTokenDataset:
    """Uniform random next-token windows sampled across memory-mapped shards."""

    def __init__(self, shards, context_length):
        if context_length < 1:
            raise ValueError("context_length must be at least one.")
        if not shards:
            raise ValueError("A sharded dataset requires at least one token shard.")
        self.shards = list(shards)
        self.context_length = int(context_length)
        if any(not isinstance(shard, torch.Tensor) or shard.ndim != 1 for shard in self.shards):
            raise ValueError("Every token shard must be a one-dimensional tensor.")
        self.token_counts = [int(shard.numel()) for shard in self.shards]
        self.window_counts = [count - self.context_length for count in self.token_counts]
        if any(count <= 0 for count in self.window_counts):
            raise ValueError(
                "Every token shard must contain at least context_length + 1 tokens."
            )
        cumulative = []
        total = 0
        for count in self.window_counts:
            total += count
            cumulative.append(total)
        self.cumulative_windows = torch.tensor(cumulative, dtype=torch.long)
        self.window_count = total
        self.token_count = sum(self.token_counts)

    def __len__(self):
        return self.token_count

    def get_batch(self, batch_size, context_length, device):
        if context_length != self.context_length:
            raise ValueError(
                f"Dataset context length is {self.context_length}, not {context_length}."
            )
        if batch_size < 1:
            raise ValueError("batch_size must be at least one.")

        global_starts = torch.randint(0, self.window_count, (batch_size,))
        shard_indices = torch.searchsorted(
            self.cumulative_windows, global_starts, right=True
        )
        previous = torch.zeros_like(shard_indices)
        has_previous = shard_indices > 0
        previous[has_previous] = self.cumulative_windows[
            shard_indices[has_previous] - 1
        ]
        local_starts = global_starts - previous

        # Assemble on CPU first, then transfer each contiguous batch to the target
        # device. Source tensors remain file-backed and are never copied wholesale.
        combined = torch.empty(
            (batch_size, context_length + 1), dtype=torch.long, device="cpu"
        )
        offsets = torch.arange(context_length + 1, dtype=torch.long)
        for shard_index in torch.unique(shard_indices).tolist():
            rows = torch.nonzero(shard_indices == shard_index, as_tuple=False).flatten()
            positions = local_starts[rows].unsqueeze(1) + offsets.unsqueeze(0)
            selected = self.shards[shard_index][positions]
            combined[rows] = selected.to(dtype=torch.long)

        inputs = combined[:, :-1].to(device=device, non_blocking=True)
        targets = combined[:, 1:].to(device=device, non_blocking=True)
        return inputs, targets


def load_sharded_token_splits(manifest_path, tokenizer, context_length):
    """Load and verify train/validation token shards listed by a shard manifest."""
    manifest_file = Path(manifest_path).resolve()
    if not manifest_file.is_file():
        raise FileNotFoundError(f"Token shard manifest does not exist: {manifest_file}")
    try:
        manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid token shard manifest: {error}") from error
    if not isinstance(manifest, dict):
        raise ValueError("Token shard manifest must contain a JSON object.")
    if manifest.get("format") != "odin_token_shards" or manifest.get("format_version") != 1:
        raise ValueError("Unsupported token shard manifest format.")
    if manifest.get("tokenizer_sha256") != tokenizer_fingerprint(tokenizer):
        raise ValueError("Token shard manifest was built with a different tokenizer.")
    if manifest.get("vocab_size") != tokenizer.vocab_size:
        raise ValueError("Token shard vocabulary size differs from the active tokenizer.")
    if manifest.get("byteorder") != sys.byteorder:
        raise ValueError(
            f"Token shards use {manifest.get('byteorder')} byte order; this runtime uses {sys.byteorder}."
        )

    dtype_name = manifest.get("storage_dtype")
    if isinstance(tokenizer, ByteTokenizer):
        expected_dtype, dtype, itemsize = "uint8", torch.uint8, 1
    elif isinstance(tokenizer, ByteBPETokenizer):
        expected_dtype, dtype, itemsize = "int32", torch.int32, 4
    else:
        raise ValueError(f"Unsupported tokenizer type for sharded data: {type(tokenizer).__name__}")
    if dtype_name != expected_dtype:
        raise ValueError(
            f"Token shard storage dtype is {dtype_name!r}; tokenizer requires {expected_dtype!r}."
        )
    if manifest.get("tokenizer_type") != tokenizer.to_dict().get("type"):
        raise ValueError("Token shard tokenizer type differs from the active tokenizer.")

    summary = manifest.get("summary")
    if not isinstance(summary, dict):
        raise ValueError("Token shard manifest summary must be an object.")
    validation_fraction = manifest.get("validation_fraction")
    if (
        not isinstance(validation_fraction, (int, float))
        or isinstance(validation_fraction, bool)
        or not 0.0 < validation_fraction < 1.0
    ):
        raise ValueError("Token shard manifest has an invalid validation_fraction.")
    manifest_context = manifest.get("context_length")
    if not isinstance(manifest_context, int) or isinstance(manifest_context, bool) or manifest_context < 1:
        raise ValueError("Token shard manifest has an invalid context_length.")

    shard_records = manifest.get("shards")
    if not isinstance(shard_records, list) or not shard_records:
        raise ValueError("Token shard manifest must contain a non-empty shards list.")

    base_dir = manifest_file.parent.resolve()
    loaded = {"train": [], "validation": []}
    seen_paths = set()
    observed = {"train": 0, "validation": 0}
    for index, record in enumerate(shard_records):
        if not isinstance(record, dict):
            raise ValueError(f"Shard record {index} must be an object.")
        split = record.get("split")
        if split not in loaded:
            raise ValueError(f"Shard record {index} has an invalid split.")
        relative_path = record.get("path")
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError(f"Shard record {index} requires a relative path.")
        relative = Path(relative_path)
        if relative.is_absolute() or relative.name != relative_path or "\\" in relative_path:
            raise ValueError(f"Shard path must be a simple relative filename: {relative_path}")
        shard_path = (base_dir / relative).resolve()
        try:
            shard_path.relative_to(base_dir)
        except ValueError as error:
            raise ValueError(f"Shard path escapes the manifest directory: {relative_path}") from error
        if shard_path == base_dir or not shard_path.is_file():
            raise FileNotFoundError(f"Token shard does not exist: {shard_path}")
        canonical_path = str(shard_path)
        if canonical_path in seen_paths:
            raise ValueError(f"Token shard is referenced more than once: {relative_path}")
        seen_paths.add(canonical_path)

        token_count = record.get("token_count")
        if not isinstance(token_count, int) or isinstance(token_count, bool) or token_count <= context_length:
            raise ValueError(
                f"Shard {relative_path} must contain at least {context_length + 1} tokens."
            )
        expected_bytes = token_count * itemsize
        actual_bytes = shard_path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"Shard byte size does not match token_count: {relative_path}")
        if record.get("bytes") != actual_bytes:
            raise ValueError(f"Shard manifest byte count does not match file size: {relative_path}")
        expected_hash = record.get("sha256")
        if not isinstance(expected_hash, str) or sha256_file(shard_path) != expected_hash:
            raise ValueError(f"Shard SHA-256 verification failed: {relative_path}")

        tokens = torch.from_file(
            str(shard_path),
            shared=False,
            size=token_count,
            dtype=dtype,
        )
        if dtype == torch.int32:
            minimum_token = int(tokens.min().item())
            maximum_token = int(tokens.max().item())
            if minimum_token < 0 or maximum_token >= tokenizer.vocab_size:
                raise ValueError(
                    f"Token ID outside tokenizer vocabulary in shard: {relative_path}"
                )
        loaded[split].append(tokens)
        observed[split] += token_count

    for split in ("train", "validation"):
        if not loaded[split]:
            raise ValueError(f"Token shard manifest has no {split} shards.")
        expected = summary.get(f"{split}_tokens")
        if expected != observed[split]:
            raise ValueError(f"Manifest {split} token count does not match its shard records.")

    train_data = ShardedTokenDataset(loaded["train"], context_length)
    val_data = ShardedTokenDataset(loaded["validation"], context_length)
    summary = manifest["summary"]
    info = {
        "path": str(manifest_file),
        "raw_bytes": int(summary.get("source_corpus_bytes", 0)),
        "total_tokens": observed["train"] + observed["validation"],
        "train_tokens": observed["train"],
        "validation_tokens": observed["validation"],
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "storage_dtype": dtype_name,
        "storage_mode": "memory_mapped_shards",
        "validation_fraction": float(validation_fraction),
        "train_shards": len(loaded["train"]),
        "validation_shards": len(loaded["validation"]),
        "source_corpus_sha256": manifest.get("source_corpus_sha256"),
        "source_provenance_sha256": manifest.get("source_provenance_sha256"),
    }
    return train_data, val_data, info
