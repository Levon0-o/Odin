"""Preflight audit for ODIN assistant-only instruction datasets.

The audit uses the exact loader used by training, so split, role, duplicate,
tokenizer, and supervised-window validation match the training pipeline.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from odin.hashes import sha256_file
from odin.instruction_data import load_instruction_dataset
from odin.tokenizer import load_tokenizer


MAX_DATASET_BYTES = 100 * 1024 * 1024
SCHEMA_VERSION = 1


def build_audit_report(
    dataset_path: str | Path,
    tokenizer_path: str | Path,
    *,
    context_length: int,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> dict[str, Any]:
    """Validate a dataset using the trainer loader and return provenance metrics."""
    dataset = Path(dataset_path)
    tokenizer_file = Path(tokenizer_path)
    if not dataset.is_file():
        raise FileNotFoundError(f"Instruction dataset not found: {dataset}")
    if not tokenizer_file.is_file():
        raise FileNotFoundError(
            f"Tokenizer file not found: {tokenizer_file}. "
            "Pass the tokenizer used by the initialization checkpoint."
        )
    dataset_bytes = dataset.stat().st_size
    if dataset_bytes > MAX_DATASET_BYTES:
        raise ValueError(
            f"Instruction dataset exceeds the {MAX_DATASET_BYTES}-byte audit limit."
        )
    if isinstance(context_length, bool) or not isinstance(context_length, int):
        raise TypeError("context_length must be an integer.")
    if context_length < 8:
        raise ValueError("context_length must be at least 8.")

    tokenizer = load_tokenizer(tokenizer_file)
    tokenizer_data = tokenizer.to_dict()
    tokenizer_fingerprint = hashlib.sha256(
        json.dumps(tokenizer_data, sort_keys=True).encode("utf-8")
    ).hexdigest()

    loaded = load_instruction_dataset(
        dataset,
        tokenizer,
        context_length,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    metadata = loaded[-1]
    # Do not keep token and loss-mask buffers alive while serializing the report.
    del loaded

    source_declarations = metadata.get("source_counts", {})
    warnings: list[str] = []
    if metadata["record_count"] < 100:
        warnings.append(
            "Fewer than 100 conversations: treat validation metrics as highly tentative."
        )
    if len(source_declarations) < 3:
        warnings.append(
            "Fewer than three distinct source/licence declarations; review topic and source diversity."
        )
    if metadata["validation_examples"] < 10:
        warnings.append(
            "Fewer than ten validation conversations; the validation estimate may be unstable."
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "passed_with_warnings" if warnings else "passed",
        "dataset_path": str(dataset),
        "dataset_bytes": dataset_bytes,
        "dataset_sha256": sha256_file(dataset),
        "tokenizer_path": str(tokenizer_file),
        "tokenizer_sha256": tokenizer_fingerprint,
        "context_length": context_length,
        "validation_fraction": validation_fraction,
        "seed": seed,
        "dataset": metadata,
        "warnings": warnings,
        "permission_notice": (
            "Source and licence declarations are supplied by the dataset author. "
            "ODIN validates that they are present and use_allowed is true; it does "
            "not independently verify licences, terms, ownership, or permission."
        ),
        "training_boundary": (
            "This audit does not train a model, modify a checkpoint, or change the dataset."
        ),
    }


def write_audit_report(report: dict[str, Any], path: str | Path) -> None:
    """Write an audit report atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(destination)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit an assistant-only ODIN instruction dataset before training."
    )
    parser.add_argument("--data", required=True, help="Instruction conversation JSONL.")
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Exact tokenizer JSON used by the initialization checkpoint.",
    )
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", default="runs/instruction-audit.json")
    args = parser.parse_args(argv)

    try:
        report = build_audit_report(
            args.data,
            args.tokenizer,
            context_length=args.context_length,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
        write_audit_report(report, args.report)
    except (OSError, TypeError, ValueError) as exc:
        print(f"ODIN instruction audit failed: {exc}", file=sys.stderr)
        return 2

    dataset = report["dataset"]
    print(f"Status: {report['status']}")
    print(f"Conversations: {dataset['record_count']}")
    print(
        f"Train / validation: {dataset['train_examples']} / "
        f"{dataset['validation_examples']} conversations"
    )
    print(
        f"Assistant target tokens: {dataset['train_assistant_target_tokens']} train, "
        f"{dataset['validation_assistant_target_tokens']} validation"
    )
    print(f"Tokenizer vocabulary: {dataset['tokenizer_vocab_size']}")
    print(f"Source/licence declarations: {len(dataset['source_counts'])}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print(f"Report: {args.report}")
    print(
        "Permission reminder: declarations are not independently verified; "
        "review every source and its training terms."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
