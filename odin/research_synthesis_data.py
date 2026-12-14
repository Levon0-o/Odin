"""Convert reviewed research synthesis records into ODIN instruction data.

Each record is validated against the inspected evidence brief and citation
contract before it is allowed into the existing assistant-only instruction
trainer. Licence and privacy attestations remain user-supplied declarations.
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
from odin.research_evidence import (
    DEFAULT_BRIEF_OPTIONS,
    build_evidence_brief,
    build_evidence_synthesis_prompt,
    validate_evidence_synthesis,
)


MAX_INPUT_BYTES = 20 * 1024 * 1024
MAX_RECORDS = 2_000
ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}$")
REQUIRED_FIELDS = {
    "id",
    "source",
    "license",
    "use_allowed",
    "privacy_reviewed",
    "report",
    "synthesis",
}


class ResearchSynthesisDatasetError(ValueError):
    """Research synthesis training candidates failed validation."""


def _normalise_question(value: Any, label: str) -> str:
    if not isinstance(value, str):
        raise ResearchSynthesisDatasetError(f"{label} must be a string.")
    value = " ".join(unicodedata.normalize("NFC", value).split())
    if not value or len(value) > 2_000:
        raise ResearchSynthesisDatasetError(f"{label} must contain 1–2000 characters.")
    return value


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
        raise ResearchSynthesisDatasetError(
            f"Input exceeds the {MAX_INPUT_BYTES}-byte size limit."
        )
    rows: list[tuple[int, Any]] = []
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if len(rows) >= MAX_RECORDS:
                raise ResearchSynthesisDatasetError(
                    f"Input exceeds the {MAX_RECORDS}-record limit."
                )
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ResearchSynthesisDatasetError(
                    f"Line {line_number} is not valid JSON: {exc.msg}."
                ) from exc
            rows.append((line_number, record))
    if not rows:
        raise ResearchSynthesisDatasetError(f"Dataset is empty: {path}")
    return rows


def _evaluation_questions(path: Path) -> tuple[set[str], str]:
    questions: set[str] = set()
    rows = _load_jsonl(path)
    seen_ids: set[str] = set()
    for line_number, raw in rows:
        allowed_fields = {
            "id", "report", "required_claim_ids", "require_uncertainty"
        }
        if (
            not isinstance(raw, Mapping)
            or not {"id", "report"}.issubset(raw)
            or set(raw) - allowed_fields
        ):
            raise ResearchSynthesisDatasetError(
                f"Evaluation line {line_number} must contain id and report, with only optional benchmark metadata."
            )
        case_id = raw["id"]
        if not isinstance(case_id, str) or not ID_PATTERN.fullmatch(case_id):
            raise ResearchSynthesisDatasetError(
                f"Evaluation line {line_number} has an invalid id."
            )
        if case_id in seen_ids:
            raise ResearchSynthesisDatasetError(
                f"Evaluation line {line_number} repeats id {case_id!r}."
            )
        seen_ids.add(case_id)
        try:
            brief = build_evidence_brief(raw["report"], **DEFAULT_BRIEF_OPTIONS)
        except (TypeError, ValueError) as exc:
            raise ResearchSynthesisDatasetError(
                f"Evaluation line {line_number} has an invalid evidence report: {exc}"
            ) from exc
        question_key = brief.question.casefold()
        if question_key in questions:
            raise ResearchSynthesisDatasetError(
                f"Evaluation set repeats question {brief.question!r}."
            )
        questions.add(question_key)
    return questions, sha256_file(path)


def convert_research_synthesis_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    evaluation_path: str | Path,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Validate synthesis candidates and write instruction JSONL plus manifest."""
    source = Path(input_path)
    destination = Path(output_path)
    manifest_path = destination.with_suffix(destination.suffix + ".manifest.json")
    evaluation = Path(evaluation_path)

    if not source.is_file():
        raise FileNotFoundError(f"Research synthesis source dataset not found: {source}")
    if not evaluation.is_file():
        raise FileNotFoundError(f"Research synthesis evaluation set not found: {evaluation}")
    resolved_source = source.resolve()
    resolved_destination = destination.resolve()
    resolved_manifest = manifest_path.resolve()
    resolved_evaluation = evaluation.resolve()

    if resolved_source in {resolved_destination, resolved_manifest, resolved_evaluation}:
        raise ResearchSynthesisDatasetError(
            "Training input must be distinct from output, manifest, and evaluation paths."
        )
    if resolved_evaluation in {resolved_destination, resolved_manifest}:
        raise ResearchSynthesisDatasetError(
            "Evaluation input must be distinct from output and manifest paths."
        )
    if not overwrite and (destination.exists() or manifest_path.exists()):
        raise FileExistsError(
            f"Output or manifest already exists. Choose another path or pass --overwrite: {destination}"
        )

    eval_questions, evaluation_sha256 = _evaluation_questions(evaluation)
    rows = _load_jsonl(source)
    seen_ids: set[str] = set()
    seen_questions: set[str] = set()
    seen_conversations: set[str] = set()
    source_counts: dict[str, int] = {}
    license_counts: dict[str, int] = {}
    converted: list[dict[str, Any]] = []

    for line_number, raw in rows:
        if not isinstance(raw, Mapping):
            raise ResearchSynthesisDatasetError(f"Line {line_number} must be a JSON object.")
        unknown = set(raw) - REQUIRED_FIELDS
        missing = REQUIRED_FIELDS - set(raw)
        if unknown:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} has unknown fields: {', '.join(sorted(map(str, unknown)))}."
            )
        if missing:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} is missing fields: {', '.join(sorted(missing))}."
            )

        example_id = raw["id"]
        if not isinstance(example_id, str) or not ID_PATTERN.fullmatch(example_id):
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} id must use 1–96 letters, digits, '.', '_' or '-'."
            )
        if example_id in seen_ids:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} repeats id {example_id!r}."
            )
        seen_ids.add(example_id)

        source_name, license_name = raw["source"], raw["license"]
        if not isinstance(source_name, str) or not source_name.strip():
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} source must be a non-empty string."
            )
        if not isinstance(license_name, str) or not license_name.strip():
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} license must be a non-empty string."
            )
        source_name = " ".join(source_name.split())
        license_name = " ".join(license_name.split())
        if len(source_name) > 500 or len(license_name) > 200:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} source or license declaration is too long."
            )

        if raw["use_allowed"] is not True:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} ({example_id}): use_allowed must be true only "
                "after checking that the source licence and terms permit model training."
            )
        if raw["privacy_reviewed"] is not True:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} ({example_id}): privacy_reviewed must be true "
                "only after checking the example for unnecessary personal or sensitive data."
            )

        try:
            brief = build_evidence_brief(raw["report"], **DEFAULT_BRIEF_OPTIONS)
            synthesis = validate_evidence_synthesis(raw["synthesis"], brief)
        except (TypeError, ValueError) as exc:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} ({example_id}) has an invalid report or synthesis: {exc}"
            ) from exc

        question_key = _normalise_question(brief.question, f"Line {line_number} question").casefold()
        if question_key in seen_questions:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} duplicates a normalized training question."
            )
        seen_questions.add(question_key)
        if question_key in eval_questions:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} question overlaps the held-out synthesis evaluation set."
            )

        messages = [
            {"role": "user", "content": build_evidence_synthesis_prompt(brief)},
            {"role": "assistant", "content": synthesis.to_json()},
        ]
        content_hash = _canonical_hash(messages)
        if content_hash in seen_conversations:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} duplicates normalized conversation content."
            )
        seen_conversations.add(content_hash)

        try:
            instruction_record = validate_instruction_record({
                "id": example_id,
                "source": source_name,
                "license": license_name,
                "use_allowed": True,
                "messages": messages,
            }, line_number)
        except (TypeError, ValueError) as exc:
            raise ResearchSynthesisDatasetError(
                f"Line {line_number} ({example_id}) has an invalid instruction record: {exc}"
            ) from exc
        instruction_record["use_allowed"] = True
        converted.append(instruction_record)
        source_counts[source_name] = source_counts.get(source_name, 0) + 1
        license_counts[license_name] = license_counts.get(license_name, 0) + 1

    output_bytes = "".join(
        json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        for record in converted
    ).encode("utf-8")
    manifest = {
        "schema_version": 1,
        "format": "odin_research_synthesis_instruction_jsonl_v1",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "input_path": str(source),
        "input_sha256": sha256_file(source),
        "output_path": str(destination),
        "output_sha256": hashlib.sha256(output_bytes).hexdigest(),
        "evaluation_path": str(evaluation),
        "evaluation_sha256": evaluation_sha256,
        "record_count": len(converted),
        "example_ids": [record["id"] for record in converted],
        "source_counts": source_counts,
        "license_counts": license_counts,
        "brief_options": dict(DEFAULT_BRIEF_OPTIONS),
        "privacy_reviewed_records": len(converted),
        "permission_notice": (
            "Source, licence, use_allowed, and privacy_reviewed declarations are "
            "user supplied. ODIN validates the declarations but does not independently "
            "verify copyright, licence compatibility, or privacy adequacy."
        ),
        "split_notice": (
            "The ODIN instruction loader deterministically splits records by id. "
            "The held-out synthesis evaluation set must remain outside this training file."
        ),
    }
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    ).encode("utf-8")

    destination.parent.mkdir(parents=True, exist_ok=True)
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
        description="Convert reviewed ODIN research syntheses into instruction fine-tuning JSONL."
    )
    parser.add_argument("--input", required=True, help="Reviewed synthesis candidate JSONL.")
    parser.add_argument("--output", required=True, help="Instruction JSONL output path.")
    parser.add_argument(
        "--evaluation",
        default="data/research_synthesis_eval.example.jsonl",
        help="Held-out synthesis evaluation JSONL.",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    try:
        report = convert_research_synthesis_dataset(
            args.input,
            args.output,
            evaluation_path=args.evaluation,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError) as exc:
        print(f"ODIN research synthesis dataset conversion failed: {exc}", file=sys.stderr)
        return 2

    print(f"Converted examples: {report['record_count']}")
    print(f"Training dataset: {report['output_path']}")
    print(f"Provenance manifest: {report['manifest_path']}")
    print(f"Dataset SHA-256: {report['output_sha256']}")
    print(
        "Licence and privacy attestations were recorded, not independently verified. "
        "Review every source and example before training."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
