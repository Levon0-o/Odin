"""Reproducible, lexical-proxy evaluation for ODIN conversational checkpoints.

This benchmark measures response presence and expected phrase coverage. It does
not establish semantic correctness, factuality, safety, or general intelligence.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from odin.hashes import sha256_file
from odin.jarvis.providers.base import AIMessage
from odin.jarvis.providers.odin import OdinProvider


SCHEMA_VERSION = 1
MAX_DATASET_BYTES = 5 * 1024 * 1024
MAX_CASES = 250
CASE_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MAX_MESSAGES = 10
MAX_MESSAGE_CHARS = 4_000
MAX_TOTAL_PROMPT_CHARS = 12_000
MAX_EXPECTED_GROUPS = 20
MAX_TERMS_PER_GROUP = 8
MAX_TERM_CHARS = 80
MAX_STORED_RESPONSE_CHARS = 2_000


class BenchmarkFormatError(ValueError):
    """The conversation benchmark is malformed or outside configured limits."""


@dataclass(frozen=True)
class ConversationCase:
    case_id: str
    category: str
    messages: tuple[AIMessage, ...]
    expected_any: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: str
    response_nonempty: bool
    response_chars: int
    expected_groups_total: int
    expected_groups_matched: int
    expected_group_coverage: float
    all_expected_groups_matched: bool
    response: str
    error_type: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvaluationReport:
    schema_version: int
    created_at: str
    checkpoint_sha256: str
    dataset_sha256: str
    model: str
    device: str
    sampling: dict[str, Any]
    total_cases: int
    successful_cases: int
    nonempty_responses: int
    nonempty_response_rate: float
    expected_groups_total: int
    expected_groups_matched: int
    expected_group_coverage: float
    fully_matched_cases: int
    fully_matched_case_rate: float
    results: tuple[CaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["results"] = [item.to_dict() for item in self.results]
        payload["metric_scope"] = (
            "Lexical proxy only. Expected phrase coverage does not measure "
            "semantic correctness, factuality, safety, or general intelligence."
        )
        return payload

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def _normalize_term(value: Any, *, line_number: int, group_index: int, term_index: int) -> str:
    if not isinstance(value, str):
        raise BenchmarkFormatError(
            f"Line {line_number}, expected group {group_index}, term {term_index}: "
            "expected phrases must be strings."
        )
    normalized = " ".join(value.casefold().split())
    if not normalized or len(normalized) > MAX_TERM_CHARS:
        raise BenchmarkFormatError(
            f"Line {line_number}, expected group {group_index}, term {term_index}: "
            f"phrase must contain 1–{MAX_TERM_CHARS} characters."
        )
    return normalized


def validate_case(record: Any, line_number: int) -> ConversationCase:
    """Validate one benchmark case; conversations must end on a user turn."""
    if not isinstance(record, dict):
        raise BenchmarkFormatError(f"Line {line_number}: each record must be an object.")

    required = {"id", "category", "messages", "expected_any"}
    unknown = set(record) - required
    missing = required - set(record)
    if unknown:
        raise BenchmarkFormatError(
            f"Line {line_number}: unknown fields: {', '.join(sorted(map(str, unknown)))}."
        )
    if missing:
        raise BenchmarkFormatError(
            f"Line {line_number}: missing fields: {', '.join(sorted(missing))}."
        )

    case_id = record["id"]
    if not isinstance(case_id, str) or not CASE_ID_PATTERN.fullmatch(case_id):
        raise BenchmarkFormatError(
            f"Line {line_number}: id must use lowercase letters, digits, '_' or '-'."
        )
    category = record["category"]
    if not isinstance(category, str) or not CASE_ID_PATTERN.fullmatch(category):
        raise BenchmarkFormatError(
            f"Line {line_number}: category must use lowercase letters, digits, '_' or '-'."
        )

    raw_messages = record["messages"]
    if (
        not isinstance(raw_messages, list)
        or not raw_messages
        or len(raw_messages) > MAX_MESSAGES
    ):
        raise BenchmarkFormatError(
            f"Line {line_number}: messages must contain 1–{MAX_MESSAGES} entries."
        )

    messages: list[AIMessage] = []
    expected_role = "user"
    total_chars = 0
    for index, raw_message in enumerate(raw_messages):
        if not isinstance(raw_message, dict) or set(raw_message) != {"role", "content"}:
            raise BenchmarkFormatError(
                f"Line {line_number}, message {index}: expected exactly role and content."
            )
        role = raw_message["role"]
        content = raw_message["content"]
        if role != expected_role:
            raise BenchmarkFormatError(
                f"Line {line_number}, message {index}: expected {expected_role!r}, "
                f"got {role!r}."
            )
        if not isinstance(content, str):
            raise BenchmarkFormatError(
                f"Line {line_number}, message {index}: content must be a string."
            )
        content = content.strip()
        if not content or len(content) > MAX_MESSAGE_CHARS:
            raise BenchmarkFormatError(
                f"Line {line_number}, message {index}: content must contain "
                f"1–{MAX_MESSAGE_CHARS} characters."
            )
        total_chars += len(content)
        if total_chars > MAX_TOTAL_PROMPT_CHARS:
            raise BenchmarkFormatError(
                f"Line {line_number}: conversation exceeds the prompt character limit."
            )
        messages.append(AIMessage(role, content))
        expected_role = "assistant" if role == "user" else "user"

    if messages[-1].role != "user":
        raise BenchmarkFormatError(
            f"Line {line_number}: a benchmark conversation must end with a user message."
        )

    raw_groups = record["expected_any"]
    if (
        not isinstance(raw_groups, list)
        or not raw_groups
        or len(raw_groups) > MAX_EXPECTED_GROUPS
    ):
        raise BenchmarkFormatError(
            f"Line {line_number}: expected_any must contain 1–{MAX_EXPECTED_GROUPS} groups."
        )

    groups: list[tuple[str, ...]] = []
    for group_index, raw_group in enumerate(raw_groups):
        if (
            not isinstance(raw_group, list)
            or not raw_group
            or len(raw_group) > MAX_TERMS_PER_GROUP
        ):
            raise BenchmarkFormatError(
                f"Line {line_number}, expected group {group_index}: "
                f"expected 1–{MAX_TERMS_PER_GROUP} alternative phrases."
            )
        terms = tuple(dict.fromkeys(
            _normalize_term(
                term,
                line_number=line_number,
                group_index=group_index,
                term_index=term_index,
            )
            for term_index, term in enumerate(raw_group)
        ))
        groups.append(terms)

    return ConversationCase(
        case_id=case_id,
        category=category,
        messages=tuple(messages),
        expected_any=tuple(groups),
    )


def load_cases(path: str | Path) -> tuple[ConversationCase, ...]:
    """Load a bounded JSONL benchmark and reject duplicate IDs."""
    source = Path(path)
    size = source.stat().st_size
    if size > MAX_DATASET_BYTES:
        raise BenchmarkFormatError(
            f"Benchmark exceeds the {MAX_DATASET_BYTES}-byte size limit."
        )

    cases: list[ConversationCase] = []
    seen_ids: set[str] = set()
    with source.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            if len(cases) >= MAX_CASES:
                raise BenchmarkFormatError(
                    f"Benchmark exceeds the {MAX_CASES}-case limit."
                )
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise BenchmarkFormatError(
                    f"Line {line_number} is not valid JSON: {exc.msg}."
                ) from exc
            case = validate_case(record, line_number)
            if case.case_id in seen_ids:
                raise BenchmarkFormatError(
                    f"Line {line_number} repeats case id {case.case_id!r}."
                )
            seen_ids.add(case.case_id)
            cases.append(case)

    if not cases:
        raise BenchmarkFormatError("Benchmark contains no cases.")
    return tuple(cases)


def score_response(case: ConversationCase, response: str) -> CaseResult:
    """Score whether any phrase in each expected group appears in the response."""
    normalized = " ".join(str(response).casefold().split())
    def contains_phrase(phrase: str) -> bool:
        pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
        return re.search(pattern, normalized) is not None

    hits = sum(
        any(contains_phrase(term) for term in group)
        for group in case.expected_any
    )
    total = len(case.expected_any)
    nonempty = bool(normalized)
    return CaseResult(
        case_id=case.case_id,
        category=case.category,
        response_nonempty=nonempty,
        response_chars=len(str(response).strip()),
        expected_groups_total=total,
        expected_groups_matched=hits,
        expected_group_coverage=round(hits / total, 4),
        all_expected_groups_matched=hits == total,
        response=str(response).strip()[:MAX_STORED_RESPONSE_CHARS],
    )


async def evaluate_cases(
    cases: Sequence[ConversationCase],
    provider: OdinProvider,
    *,
    timeout: float = 180.0,
    checkpoint_sha256: str = "injected",
    dataset_sha256: str = "injected",
    sampling: dict[str, Any] | None = None,
) -> EvaluationReport:
    """Evaluate every case independently; one failed generation does not stop the run."""
    if not cases:
        raise ValueError("At least one conversation case is required.")
    if not math.isfinite(float(timeout)) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number.")
    results: list[CaseResult] = []
    for case in cases:
        try:
            reply = await provider.complete(case.messages, timeout=timeout)
            results.append(score_response(case, reply.content))
        except Exception as exc:
            results.append(CaseResult(
                case_id=case.case_id,
                category=case.category,
                response_nonempty=False,
                response_chars=0,
                expected_groups_total=len(case.expected_any),
                expected_groups_matched=0,
                expected_group_coverage=0.0,
                all_expected_groups_matched=False,
                response="",
                error_type=type(exc).__name__,
                error=str(exc)[:500],
            ))

    total_cases = len(results)
    successful = sum(item.error_type is None for item in results)
    nonempty = sum(item.response_nonempty for item in results)
    expected_total = sum(item.expected_groups_total for item in results)
    expected_matched = sum(item.expected_groups_matched for item in results)
    fully_matched = sum(item.all_expected_groups_matched for item in results)

    return EvaluationReport(
        schema_version=SCHEMA_VERSION,
        created_at=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256=checkpoint_sha256,
        dataset_sha256=dataset_sha256,
        model=provider.model_id,
        device=str(provider.device),
        sampling=dict(sampling or {}),
        total_cases=total_cases,
        successful_cases=successful,
        nonempty_responses=nonempty,
        nonempty_response_rate=round(nonempty / total_cases, 4) if total_cases else 0.0,
        expected_groups_total=expected_total,
        expected_groups_matched=expected_matched,
        expected_group_coverage=(
            round(expected_matched / expected_total, 4) if expected_total else 0.0
        ),
        fully_matched_cases=fully_matched,
        fully_matched_case_rate=(
            round(fully_matched / total_cases, 4) if total_cases else 0.0
        ),
        results=tuple(results),
    )


def write_report(report: EvaluationReport, path: str | Path) -> None:
    """Write the full evaluation report atomically."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(report.to_json() + "\n", encoding="utf-8")
    temporary.replace(destination)


async def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    device: str = "auto",
    max_new_tokens: int = 96,
    temperature: float = 0.1,
    top_k: int = 1,
    timeout: float = 180.0,
) -> EvaluationReport:
    cases = load_cases(dataset_path)
    provider = OdinProvider(
        checkpoint_path,
        device=device,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_k=top_k,
    )
    return await evaluate_cases(
        cases,
        provider,
        timeout=timeout,
        checkpoint_sha256=sha256_file(checkpoint_path),
        dataset_sha256=sha256_file(dataset_path),
        sampling={
            "max_new_tokens": max_new_tokens,
            "temperature": temperature,
            "top_k": top_k,
            "timeout_seconds": timeout,
        },
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate an ODIN checkpoint on a held-out conversation benchmark."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--dataset",
        default="data/conversation_eval.v1.jsonl",
        help="Held-out JSONL benchmark; do not use this file for training.",
    )
    parser.add_argument("--output", default="runs/conversation-evaluation.json")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=180.0)
    args = parser.parse_args(argv)

    if args.max_new_tokens < 1 or args.top_k < 1:
        parser.error("--max-new-tokens and --top-k must be positive.")
    if not math.isfinite(args.temperature) or args.temperature <= 0:
        parser.error("--temperature must be finite and positive.")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive.")

    try:
        report = asyncio.run(evaluate_checkpoint(
            args.checkpoint,
            args.dataset,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            timeout=args.timeout,
        ))
        write_report(report, args.output)
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"ODIN conversation evaluation failed: {exc}", file=sys.stderr)
        return 2

    print(f"Model: {report.model}")
    print(f"Device: {report.device}")
    print(f"Cases completed: {report.successful_cases}/{report.total_cases}")
    print(f"Non-empty responses: {report.nonempty_response_rate:.1%}")
    print(
        f"Expected phrase coverage: {report.expected_group_coverage:.1%} "
        f"({report.expected_groups_matched}/{report.expected_groups_total})"
    )
    print(
        f"Fully matched cases: {report.fully_matched_case_rate:.1%} "
        f"({report.fully_matched_cases}/{report.total_cases})"
    )
    print(f"Report: {args.output}")
    print(
        "Metric boundary: lexical phrase coverage is not semantic correctness, "
        "factuality, safety, or general intelligence."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
