"""Held-out structural evaluation for ODIN plan generation.

This benchmark measures plan validity and task-structure coverage. It does not
grade factual correctness, semantic quality, safety, or real-world feasibility.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from odin.hashes import sha256_file
from odin.reasoning import KINDS, ReasoningEngine, build_plan_prompt
from odin.reasoning_model import OdinCheckpointPlanGenerator


SCHEMA_VERSION = 1
MAX_DATASET_BYTES = 5 * 1024 * 1024
MAX_CASES = 250
CASE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class BenchmarkFormatError(ValueError):
    """The benchmark dataset is malformed or outside configured limits."""


@dataclass(frozen=True)
class BenchmarkCase:
    case_id: str
    task: str
    required_kinds: tuple[str, ...]
    min_steps: int


@dataclass(frozen=True)
class TaskEvaluation:
    case_id: str
    valid_plan: bool
    step_count: int | None
    minimum_steps_met: bool | None
    required_kind_coverage: float | None
    missing_required_kinds: tuple[str, ...]
    has_verification: bool
    has_delivery: bool
    review_findings: tuple[str, ...]
    error_type: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["missing_required_kinds"] = list(self.missing_required_kinds)
        result["review_findings"] = list(self.review_findings)
        return result


@dataclass(frozen=True)
class EvaluationReport:
    schema_version: int
    created_at: str
    checkpoint_sha256: str
    dataset_sha256: str
    device: str
    total_cases: int
    valid_plans: int
    valid_plan_rate: float
    minimum_step_compliance_rate: float
    required_kind_coverage: float
    required_kind_coverage_valid_only: float
    verification_rate: float
    delivery_rate: float
    results: tuple[TaskEvaluation, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["results"] = [item.to_dict() for item in self.results]
        return result

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def load_benchmark(path: str | Path) -> tuple[BenchmarkCase, ...]:
    source = Path(path)
    try:
        size = source.stat().st_size
    except OSError:
        raise
    if size > MAX_DATASET_BYTES:
        raise BenchmarkFormatError(
            f"Benchmark exceeds the {MAX_DATASET_BYTES}-byte size limit."
        )
    raw_text = source.read_text(encoding="utf-8")
    cases: list[BenchmarkCase] = []
    seen_ids: set[str] = set()
    required_fields = {"id", "task", "required_kinds", "min_steps"}

    for line_number, line in enumerate(raw_text.splitlines(), 1):
        if not line.strip():
            continue
        if len(cases) >= MAX_CASES:
            raise BenchmarkFormatError(f"Benchmark exceeds the {MAX_CASES}-case limit.")
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise BenchmarkFormatError(
                f"Line {line_number} is not valid JSON: {exc.msg}."
            ) from exc
        if not isinstance(item, Mapping):
            raise BenchmarkFormatError(f"Line {line_number} must be a JSON object.")
        unknown = set(item) - required_fields
        missing = required_fields - set(item)
        if unknown:
            raise BenchmarkFormatError(
                f"Line {line_number} has unknown fields: {', '.join(sorted(map(str, unknown)))}."
            )
        if missing:
            raise BenchmarkFormatError(
                f"Line {line_number} is missing fields: {', '.join(sorted(missing))}."
            )

        case_id = item["id"]
        if not isinstance(case_id, str) or not CASE_ID_PATTERN.fullmatch(case_id):
            raise BenchmarkFormatError(
                f"Line {line_number} has an invalid id; use lowercase letters, digits, '_' or '-'."
            )
        if case_id in seen_ids:
            raise BenchmarkFormatError(f"Line {line_number} repeats id '{case_id}'.")
        seen_ids.add(case_id)

        task = item["task"]
        if not isinstance(task, str):
            raise BenchmarkFormatError(f"Line {line_number} task must be a string.")
        task = " ".join(task.split())
        if not task or len(task) > 2_000:
            raise BenchmarkFormatError(
                f"Line {line_number} task must contain 1–2000 characters."
            )

        required_kinds = item["required_kinds"]
        if (
            not isinstance(required_kinds, list)
            or not required_kinds
            or len(required_kinds) > len(KINDS)
            or any(not isinstance(kind, str) or kind not in KINDS for kind in required_kinds)
        ):
            raise BenchmarkFormatError(
                f"Line {line_number} required_kinds must be a non-empty list of supported step kinds."
            )
        if len(set(required_kinds)) != len(required_kinds):
            raise BenchmarkFormatError(
                f"Line {line_number} required_kinds contains duplicates."
            )

        min_steps = item["min_steps"]
        if type(min_steps) is not int or not 1 <= min_steps <= 32:
            raise BenchmarkFormatError(
                f"Line {line_number} min_steps must be an integer from 1 to 32."
            )

        cases.append(BenchmarkCase(case_id, task, tuple(required_kinds), min_steps))

    if not cases:
        raise BenchmarkFormatError("Benchmark contains no test cases.")
    return tuple(cases)


def evaluate_cases(
    cases: Sequence[BenchmarkCase],
    engine: ReasoningEngine,
    *,
    checkpoint_sha256: str = "injected",
    dataset_sha256: str = "injected",
    device: str = "injected",
) -> EvaluationReport:
    if not cases:
        raise ValueError("At least one benchmark case is required.")
    results: list[TaskEvaluation] = []

    for case in cases:
        try:
            proposal = engine.propose(case.task)
            plan = proposal.plan
            step_kinds = {step.kind for step in plan.steps}
            missing = tuple(sorted(set(case.required_kinds) - step_kinds))
            coverage = (
                (len(case.required_kinds) - len(missing)) / len(case.required_kinds)
            )
            findings = tuple(f"{item.severity}:{item.code}" for item in proposal.findings)
            results.append(TaskEvaluation(
                case_id=case.case_id,
                valid_plan=True,
                step_count=len(plan.steps),
                minimum_steps_met=len(plan.steps) >= case.min_steps,
                required_kind_coverage=coverage,
                missing_required_kinds=missing,
                has_verification="verify" in step_kinds,
                has_delivery="deliver" in step_kinds,
                review_findings=findings,
            ))
        except Exception as exc:
            # One malformed model response must not prevent the rest of the
            # benchmark from running. The full raw response is never persisted.
            results.append(TaskEvaluation(
                case_id=case.case_id,
                valid_plan=False,
                step_count=None,
                minimum_steps_met=False,
                required_kind_coverage=0.0,
                missing_required_kinds=tuple(sorted(case.required_kinds)),
                has_verification=False,
                has_delivery=False,
                review_findings=(),
                error_type=type(exc).__name__,
                error=str(exc)[:500],
            ))

    total = len(results)
    valid = [item for item in results if item.valid_plan]
    valid_count = len(valid)
    valid_rate = valid_count / total
    min_compliance = sum(item.minimum_steps_met is True for item in results) / total
    coverage_overall = sum(
        item.required_kind_coverage or 0.0 for item in results
    ) / total
    coverage_valid = (
        sum(item.required_kind_coverage or 0.0 for item in valid) / valid_count
        if valid_count else 0.0
    )
    verification_rate = sum(item.has_verification for item in results) / total
    delivery_rate = sum(item.has_delivery for item in results) / total

    return EvaluationReport(
        schema_version=SCHEMA_VERSION,
        created_at=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256=checkpoint_sha256,
        dataset_sha256=dataset_sha256,
        device=device,
        total_cases=total,
        valid_plans=valid_count,
        valid_plan_rate=round(valid_rate, 4),
        minimum_step_compliance_rate=round(min_compliance, 4),
        required_kind_coverage=round(coverage_overall, 4),
        required_kind_coverage_valid_only=round(coverage_valid, 4),
        verification_rate=round(verification_rate, 4),
        delivery_rate=round(delivery_rate, 4),
        results=tuple(results),
    )


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    device: str = "auto",
    max_new_tokens: int = 1024,
) -> EvaluationReport:
    cases = load_benchmark(dataset_path)
    generator = OdinCheckpointPlanGenerator(
        checkpoint_path,
        device=device,
        max_new_tokens=max_new_tokens,
    )
    engine = ReasoningEngine(generator)
    return evaluate_cases(
        cases,
        engine,
        checkpoint_sha256=sha256_file(checkpoint_path),
        dataset_sha256=sha256_file(dataset_path),
        device=str(generator.device),
    )


def write_report(report: EvaluationReport, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(report.to_json() + "\n", encoding="utf-8")
    temporary.replace(destination)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate local ODIN planning output on a held-out JSONL benchmark."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset", default="data/reasoning_eval.example.jsonl")
    parser.add_argument("--output", default="runs/reasoning-eval.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args(argv)

    try:
        report = evaluate_checkpoint(
            args.checkpoint,
            args.dataset,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
        )
        write_report(report, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ODIN reasoning evaluation failed: {exc}", file=sys.stderr)
        return 2

    print(f"Cases: {report.total_cases}")
    print(f"Valid plans: {report.valid_plans}/{report.total_cases} ({report.valid_plan_rate:.1%})")
    print(f"Minimum-step compliance: {report.minimum_step_compliance_rate:.1%}")
    print(f"Required-kind coverage: {report.required_kind_coverage:.1%}")
    print(f"Verification rate: {report.verification_rate:.1%}")
    print(f"Delivery rate: {report.delivery_rate:.1%}")
    print(f"Report: {args.output}")
    print(
        "These are structural planning metrics, not a measure of factual accuracy "
        "or general intelligence."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
