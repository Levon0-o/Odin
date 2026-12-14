"""Convert reviewed reasoning plans into ODIN's instruction fine-tuning format.

Input plans are user-supplied training candidates. Their source and licence
declarations are required but are not independently verified by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from odin.hashes import sha256_file
from odin.instruction_data import validate_instruction_record
from odin.reasoning import build_plan_prompt, validate_plan
from odin.reasoning_eval import load_benchmark


MAX_INPUT_BYTES = 20 * 1024 * 1024
MAX_RECORDS = 10_000
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
REQUIRED_FIELDS = {"id", "source", "license", "use_allowed", "task", "plan"}


class ReasoningDatasetError(ValueError):
    """Reasoning training candidates failed validation."""


def normalize_task(task: str) -> str:
    if not isinstance(task, str):
        raise ReasoningDatasetError("task must be a string.")
    return " ".join(unicodedata.normalize("NFC", task).split())


def _canonical_hash(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _load_jsonl(path: Path) -> list[tuple[int, Any]]:
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise ReasoningDatasetError(
            f"Input exceeds the {MAX_INPUT_BYTES}-byte size limit."
        )
    rows: list[tuple[int, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if len(rows) >= MAX_RECORDS:
                raise ReasoningDatasetError(
                    f"Input exceeds the {MAX_RECORDS}-record limit."
                )
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ReasoningDatasetError(
                    f"Line {line_number} is not valid JSON: {exc.msg}."
                ) from exc
            rows.append((line_number, record))
    if not rows:
        raise ReasoningDatasetError(f"Dataset is empty: {path}")
    return rows


def convert_reasoning_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    evaluation_path: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate plan examples and write instruction JSONL plus a provenance manifest."""
    source = Path(input_path)
    destination = Path(output_path)
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")

    if not source.is_file():
        raise FileNotFoundError(f"Reasoning source dataset not found: {source}")
    if source.resolve() in {destination.resolve(), manifest_path.resolve()}:
        raise ReasoningDatasetError(
            "Input must not be the instruction output or its provenance manifest."
        )
    if evaluation_path is not None:
        evaluation = Path(evaluation_path)
        if not evaluation.is_file():
            raise FileNotFoundError(f"Evaluation dataset not found: {evaluation}")
        if evaluation.resolve() in {source.resolve(), destination.resolve()}:
            raise ReasoningDatasetError("Evaluation, training input, and output paths must be distinct.")
        if evaluation.resolve() == manifest_path.resolve():
            raise ReasoningDatasetError("Evaluation path collides with the output manifest.")
    else:
        evaluation = None

    destination.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite and (destination.exists() or manifest_path.exists()):
        raise FileExistsError(
            f"Output or manifest already exists. Choose another path or pass --overwrite: {destination}"
        )

    evaluation_tasks: set[str] = set()
    evaluation_sha256 = None
    if evaluation is not None:
        evaluation_tasks = {
            normalize_task(case.task) for case in load_benchmark(evaluation)
        }
        evaluation_sha256 = sha256_file(evaluation)

    rows = _load_jsonl(source)
    seen_ids: set[str] = set()
    seen_tasks: set[str] = set()
    seen_conversations: set[str] = set()
    source_counts: dict[str, int] = {}
    license_counts: dict[str, int] = {}
    converted: list[dict[str, Any]] = []

    for line_number, raw in rows:
        if not isinstance(raw, Mapping):
            raise ReasoningDatasetError(f"Line {line_number} must be a JSON object.")
        unknown = set(raw) - REQUIRED_FIELDS
        missing = REQUIRED_FIELDS - set(raw)
        if unknown:
            raise ReasoningDatasetError(
                f"Line {line_number} has unknown fields: {', '.join(sorted(map(str, unknown)))}."
            )
        if missing:
            raise ReasoningDatasetError(
                f"Line {line_number} is missing fields: {', '.join(sorted(missing))}."
            )

        example_id = raw["id"]
        if not isinstance(example_id, str) or not ID_PATTERN.fullmatch(example_id):
            raise ReasoningDatasetError(
                f"Line {line_number} id must use 1–96 letters, digits, '.', '_' or '-'."
            )
        if example_id in seen_ids:
            raise ReasoningDatasetError(f"Line {line_number} repeats id {example_id!r}.")
        seen_ids.add(example_id)

        source_name, license_name = raw["source"], raw["license"]
        if not isinstance(source_name, str) or not source_name.strip():
            raise ReasoningDatasetError(f"Line {line_number} source must be a non-empty string.")
        if not isinstance(license_name, str) or not license_name.strip():
            raise ReasoningDatasetError(f"Line {line_number} license must be a non-empty string.")
        source_name = " ".join(source_name.split())
        license_name = " ".join(license_name.split())
        if len(source_name) > 500 or len(license_name) > 200:
            raise ReasoningDatasetError(f"Line {line_number} source or license declaration is too long.")
        if raw["use_allowed"] is not True:
            raise ReasoningDatasetError(
                f"Line {line_number} ({example_id}): use_allowed must be true only "
                "after checking that the source licence and terms permit model training."
            )

        task = normalize_task(raw["task"])
        if not task or len(task) > 2_000:
            raise ReasoningDatasetError(f"Line {line_number} task must contain 1–2000 characters.")
        task_key = task.casefold()
        if task_key in seen_tasks:
            raise ReasoningDatasetError(
                f"Line {line_number} duplicates a normalized task already in the training set."
            )
        seen_tasks.add(task_key)
        if task_key in {item.casefold() for item in evaluation_tasks}:
            raise ReasoningDatasetError(
                f"Line {line_number} task overlaps the held-out evaluation benchmark."
            )

        try:
            plan = validate_plan(raw["plan"], requested_task=task)
        except (TypeError, ValueError) as exc:
            raise ReasoningDatasetError(
                f"Line {line_number} ({example_id}) has an invalid plan: {exc}"
            ) from exc

        messages = [
            {"role": "user", "content": build_plan_prompt(task)},
            {"role": "assistant", "content": plan.to_json()},
        ]
        conversation_hash = _canonical_hash(messages)
        if conversation_hash in seen_conversations:
            raise ReasoningDatasetError(
                f"Line {line_number} duplicates normalized conversation content."
            )
        seen_conversations.add(conversation_hash)

        try:
            instruction_record = validate_instruction_record({
                "id": example_id,
                "source": source_name,
                "license": license_name,
                "use_allowed": True,
                "messages": messages,
            }, line_number)
        except (TypeError, ValueError) as exc:
            raise ReasoningDatasetError(
                f"Line {line_number} ({example_id}) has an invalid instruction record: {exc}"
            ) from exc
        # validate_instruction_record normalizes the training fields but its
        # normalized return value omits this permission attestation.
        instruction_record["use_allowed"] = True
        converted.append(instruction_record)
        source_counts[source_name] = source_counts.get(source_name, 0) + 1
        license_counts[license_name] = license_counts.get(license_name, 0) + 1

    output_bytes = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in converted
    ).encode("utf-8")
    output_hash = hashlib.sha256(output_bytes).hexdigest()
    manifest = {
        "schema_version": 1,
        "format": "odin_reasoning_instruction_jsonl_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(source),
        "input_sha256": sha256_file(source),
        "output_path": str(destination),
        "output_sha256": output_hash,
        "evaluation_path": str(evaluation) if evaluation is not None else None,
        "evaluation_sha256": evaluation_sha256,
        "record_count": len(converted),
        "example_ids": [record["id"] for record in converted],
        "source_counts": source_counts,
        "license_counts": license_counts,
        "prompt_builder": "odin.reasoning.build_plan_prompt",
        "target_format": "validated ReasoningPlan JSON",
        "permission_notice": (
            "Source, licence, and use_allowed declarations are user supplied. "
            "ODIN requires an affirmative declaration but does not independently "
            "verify copyright, licence compatibility, or source terms."
        ),
        "split_notice": (
            "The ODIN instruction loader deterministically splits records by id. "
            "The held-out reasoning benchmark must remain outside this training file."
        ),
    }
    manifest_bytes = (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8")

    output_temp = destination.with_name(destination.name + ".tmp")
    manifest_temp = manifest_path.with_name(manifest_path.name + ".tmp")
    try:
        output_temp.write_bytes(output_bytes)
        manifest_temp.write_bytes(manifest_bytes)
        os.replace(output_temp, destination)
        os.replace(manifest_temp, manifest_path)
    finally:
        output_temp.unlink(missing_ok=True)
        manifest_temp.unlink(missing_ok=True)

    manifest["manifest_path"] = str(manifest_path)
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert reviewed ODIN plan examples into instruction fine-tuning JSONL."
    )
    parser.add_argument("--input", required=True, help="Reviewed plan-example JSONL.")
    parser.add_argument("--output", required=True, help="Instruction JSONL output path.")
    parser.add_argument(
        "--evaluation",
        default="data/reasoning_eval.example.jsonl",
        help="Held-out benchmark to exclude from training (default: example benchmark).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing output and manifest.",
    )
    args = parser.parse_args(argv)
    try:
        report = convert_reasoning_dataset(
            args.input,
            args.output,
            evaluation_path=args.evaluation,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError) as exc:
        print(f"ODIN reasoning dataset conversion failed: {exc}", file=sys.stderr)
        return 2

    print(f"Converted examples: {report['record_count']}")
    print(f"Training dataset: {report['output_path']}")
    print(f"Provenance manifest: {report['manifest_path']}")
    print(f"Dataset SHA-256: {report['output_sha256']}")
    print(
        "Licence declarations were recorded, not independently verified. "
        "Review source permissions before training."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
