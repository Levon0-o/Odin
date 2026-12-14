"""Validated conversation datasets for assistant-only instruction fine-tuning."""

import hashlib
import json
import unicodedata
from array import array
from pathlib import Path

import torch


ROLE_PREFIXES = {
    "system": "SYSTEM:\n",
    "user": "USER:\n",
    "assistant": "ASSISTANT:\n",
}
ASSISTANT_END_MARKER = "<|assistant_end|>"


def _normalize_content(value, line_number, message_index):
    if not isinstance(value, str):
        raise ValueError(
            f"Line {line_number}, message {message_index}: content must be a string."
        )
    normalized = unicodedata.normalize("NFC", value.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")).strip()
    if not normalized:
        raise ValueError(
            f"Line {line_number}, message {message_index}: content cannot be empty."
        )
    if ASSISTANT_END_MARKER in normalized:
        raise ValueError(
            f"Line {line_number}, message {message_index}: content contains the "
            "reserved assistant end marker."
        )
    return normalized


def validate_instruction_record(record, line_number):
    """Validate one instruction example, including its source-use declaration."""
    if not isinstance(record, dict):
        raise ValueError(f"Line {line_number}: each JSONL record must be an object.")

    example_id = record.get("id")
    if not isinstance(example_id, str) or not example_id.strip():
        raise ValueError(f"Line {line_number}: 'id' must be a non-empty string.")
    source = record.get("source")
    license_name = record.get("license")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"Line {line_number}: 'source' must be a non-empty string.")
    if not isinstance(license_name, str) or not license_name.strip():
        raise ValueError(f"Line {line_number}: 'license' must be a non-empty string.")
    if record.get("use_allowed") is not True:
        raise ValueError(
            f"Line {line_number}, example {example_id!r}: set 'use_allowed' to true "
            "only after checking the source licence and terms for training use."
        )

    messages = record.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        raise ValueError(
            f"Line {line_number}, example {example_id!r}: 'messages' needs at least "
            "one user and one assistant message."
        )

    normalized_messages = []
    if isinstance(messages[0], dict) and messages[0].get("role") == "system" and len(messages) == 1:
        raise ValueError(f"Line {line_number}: system message must be followed by a conversation.")

    expected_role = "user"
    assistant_count = 0
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"Line {line_number}, message {index}: message must be an object.")
        role = message.get("role")
        if index == 0 and role == "system":
            normalized_messages.append({
                "role": "system",
                "content": _normalize_content(message.get("content"), line_number, index),
            })
            continue
        if role not in ("user", "assistant"):
            raise ValueError(
                f"Line {line_number}, message {index}: role must be 'user' or 'assistant' "
                "(one optional system message is allowed at the beginning)."
            )
        if role != expected_role:
            raise ValueError(
                f"Line {line_number}, message {index}: expected {expected_role!r}, got {role!r}."
            )
        normalized_messages.append({
            "role": role,
            "content": _normalize_content(message.get("content"), line_number, index),
        })
        if role == "assistant":
            assistant_count += 1
            expected_role = "user"
        else:
            expected_role = "assistant"

    if assistant_count < 1 or normalized_messages[-1]["role"] != "assistant":
        raise ValueError(
            f"Line {line_number}, example {example_id!r}: conversation must end with an assistant response."
        )

    return {
        "id": example_id.strip(),
        "source": source.strip(),
        "license": license_name.strip(),
        "messages": normalized_messages,
    }


def _append_segment(token_ids, target_mask, tokenizer, role, content, supervise):
    """Encode prefix/body separately so chat inference can use identical boundaries."""
    prefix = tokenizer.encode(ROLE_PREFIXES[role])
    body = tokenizer.encode(content)
    if supervise:
        suffix = (
            tokenizer.encode("\n")
            + tokenizer.encode(ASSISTANT_END_MARKER)
        )
    else:
        suffix = tokenizer.encode("\n")

    token_ids.extend(prefix)
    target_mask.extend([0] * len(prefix))
    token_ids.extend(body)
    target_mask.extend([1 if supervise else 0] * len(body))
    token_ids.extend(suffix)
    target_mask.extend([1 if supervise else 0] * len(suffix))


def _valid_window_starts(target_mask, context_length):
    """Find input windows that contain at least one supervised next-token target."""
    if len(target_mask) < context_length + 1:
        return torch.empty(0, dtype=torch.long)

    mask = torch.frombuffer(target_mask, dtype=torch.uint8)
    target_positions = mask[1:].to(torch.int32)
    prefix = torch.cat((
        torch.zeros(1, dtype=torch.int32),
        torch.cumsum(target_positions, dim=0),
    ))
    counts = prefix[context_length:] - prefix[:-context_length]
    return torch.nonzero(counts > 0, as_tuple=False).flatten()


def load_instruction_dataset(
    path,
    tokenizer,
    context_length,
    validation_fraction=0.1,
    seed=42,
):
    """Load JSONL conversations, split by example ID, and mask non-assistant targets.

    Short conversations are right-padded with token ID 0 to one context window;
    padding targets are masked. Long conversations use windows that never cross
    conversation boundaries.

    JSONL records require id, source, license, use_allowed=true and messages.
    The licence declaration is recorded, not independently verified.
    """
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if context_length < 1:
        raise ValueError("context_length must be positive.")

    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Instruction dataset not found: {source_path}")

    train_tokens, train_mask = array("I"), bytearray()
    validation_tokens, validation_mask = array("I"), bytearray()
    train_start_indices, validation_start_indices = [], []
    seen_ids = set()
    seen_content_hashes = set()
    source_counts = {}
    example_counts = {"train": 0, "validation": 0}
    padding_counts = {"train": 0, "validation": 0}
    line_count = 0

    with source_path.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            line_count += 1
            try:
                raw_record = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Line {line_number}: invalid JSON ({error.msg})."
                ) from error

            record = validate_instruction_record(raw_record, line_number)
            if record["id"] in seen_ids:
                raise ValueError(f"Line {line_number}: duplicate example id {record['id']!r}.")
            seen_ids.add(record["id"])
            canonical_messages = json.dumps(
                record["messages"],
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            content_hash = hashlib.sha256(
                canonical_messages.encode("utf-8")
            ).hexdigest()
            if content_hash in seen_content_hashes:
                raise ValueError(
                    f"Line {line_number}: duplicate normalized conversation content "
                    "would leak across dataset splits."
                )
            seen_content_hashes.add(content_hash)

            split_key = hashlib.sha256(
                f"{seed}:{record['id']}".encode("utf-8")
            ).digest()
            is_validation = int.from_bytes(split_key[:8], "big") / (2 ** 64) < validation_fraction
            tokens = validation_tokens if is_validation else train_tokens
            mask = validation_mask if is_validation else train_mask
            start_indices = (
                validation_start_indices if is_validation else train_start_indices
            )
            split_name = "validation" if is_validation else "train"
            example_token_start = len(tokens)

            for message in record["messages"]:
                _append_segment(
                    tokens,
                    mask,
                    tokenizer,
                    message["role"],
                    message["content"],
                    supervise=message["role"] == "assistant",
                )
            separator = tokenizer.encode("\n")
            tokens.extend(separator)
            mask.extend([0] * len(separator))

            # Never create a sample whose input/target window crosses into another
            # conversation, even though examples share one compact backing buffer.
            example_mask = mask[example_token_start:]
            # Short conversations are right-padded to one full context window.
            # The causal model cannot attend backwards from real tokens into
            # this padding, and the zero loss mask prevents padded positions
            # from contributing targets. This lets concise examples train at
            # larger model context lengths without dropping them.
            minimum_window_length = context_length + 1
            if len(example_mask) < minimum_window_length:
                padding_length = minimum_window_length - len(example_mask)
                tokens.extend([0] * padding_length)
                mask.extend([0] * padding_length)
                padding_counts[split_name] += padding_length
                example_mask = mask[example_token_start:]
            local_starts = _valid_window_starts(example_mask, context_length)
            start_indices.extend(
                example_token_start + int(start) for start in local_starts.tolist()
            )

            example_counts[split_name] += 1
            key = f"{record['source']} | {record['license']}"
            source_counts[key] = source_counts.get(key, 0) + 1

    if line_count == 0:
        raise ValueError(f"Instruction dataset is empty: {source_path}")

    train_tensor = (
        torch.frombuffer(train_tokens, dtype=torch.int32)
        if train_tokens else torch.empty(0, dtype=torch.int32)
    )
    train_mask_tensor = (
        torch.frombuffer(train_mask, dtype=torch.uint8)
        if train_mask else torch.empty(0, dtype=torch.uint8)
    )
    validation_tensor = (
        torch.frombuffer(validation_tokens, dtype=torch.int32)
        if validation_tokens else torch.empty(0, dtype=torch.int32)
    )
    validation_mask_tensor = (
        torch.frombuffer(validation_mask, dtype=torch.uint8)
        if validation_mask else torch.empty(0, dtype=torch.uint8)
    )

    train_starts = torch.tensor(train_start_indices, dtype=torch.long)
    validation_starts = torch.tensor(validation_start_indices, dtype=torch.long)
    if train_starts.numel() == 0:
        raise ValueError(
            "Instruction dataset has no train windows containing an assistant target. "
            "Add more examples or reduce context_length."
        )
    if validation_starts.numel() == 0:
        raise ValueError(
            "Instruction dataset has no validation windows containing an assistant target. "
            "Add more examples or adjust validation_fraction/context_length."
        )

    metadata = {
        "path": str(source_path),
        "format": "instruction_jsonl_v1",
        "raw_bytes": source_path.stat().st_size,
        "record_count": line_count,
        "train_examples": example_counts["train"],
        "validation_examples": example_counts["validation"],
        "total_tokens": len(train_tensor) + len(validation_tensor),
        "train_tokens": len(train_tensor) - padding_counts["train"],
        "validation_tokens": len(validation_tensor) - padding_counts["validation"],
        "train_buffer_tokens": len(train_tensor),
        "validation_buffer_tokens": len(validation_tensor),
        "train_padding_tokens": padding_counts["train"],
        "validation_padding_tokens": padding_counts["validation"],
        "train_assistant_target_tokens": int(train_mask_tensor.sum().item()),
        "validation_assistant_target_tokens": int(validation_mask_tensor.sum().item()),
        "train_windows": int(train_starts.numel()),
        "validation_windows": int(validation_starts.numel()),
        "tokenizer_vocab_size": tokenizer.vocab_size,
        "validation_fraction": validation_fraction,
        "split_method": "sha256(seed, example_id)",
        "short_example_policy": "right_pad_token_id_0_with_zero_loss_mask",
        "source_counts": source_counts,
        "licence_notice": (
            "Source and licence declarations are user supplied; ODIN does not "
            "independently verify training permissions."
        ),
    }
    return (
        train_tensor, train_mask_tensor, train_starts,
        validation_tensor, validation_mask_tensor, validation_starts,
        metadata,
    )


def get_instruction_batch(
    data, target_mask, valid_starts, batch_size, context_length, device,
    generator=None,
):
    """Sample supervised windows with an optional independent CPU RNG."""
    if valid_starts.numel() == 0:
        raise ValueError("No valid instruction windows are available.")
    choices = torch.randint(0, valid_starts.numel(), (batch_size,), generator=generator)
    starts = valid_starts[choices]
    offsets = torch.arange(context_length)
    indices = starts.unsqueeze(1) + offsets.unsqueeze(0)
    x = data[indices]
    y = data[indices + 1]
    loss_mask = target_mask[indices + 1].to(dtype=torch.bool)
    if not torch.all(loss_mask.any(dim=1)):
        raise RuntimeError("Instruction sampler selected a window without assistant targets.")
    return (
        x.to(device=device, dtype=torch.long),
        y.to(device=device, dtype=torch.long),
        loss_mask.to(device=device),
    )
