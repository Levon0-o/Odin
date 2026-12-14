"""Held-out structural evaluation for ODIN evidence-grounded synthesis."""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from odin.hashes import sha256_file
from odin.reasoning_model import OdinCheckpointTextGenerator
from odin.research_evidence import (
    DEFAULT_BRIEF_OPTIONS,
    EvidenceSynthesis,
    ResearchEvidenceBrief,
    build_evidence_brief,
    build_evidence_synthesis_prompt,
    validate_evidence_synthesis,
)


MAX_DATASET_BYTES = 5 * 1024 * 1024
MAX_CASES = 100
MAX_REQUIRED_CLAIMS = 20


class ResearchSynthesisEvaluationError(ValueError):
    """The held-out synthesis evaluation data is malformed."""


@dataclass(frozen=True)
class ResearchSynthesisEvalCase:
    case_id: str
    report: Mapping[str, Any]
    required_claim_ids: tuple[str, ...]
    require_uncertainty: bool


@dataclass(frozen=True)
class ResearchSynthesisCaseResult:
    case_id: str
    valid_synthesis: bool
    cited_claim_ids: tuple[str, ...]
    required_claim_coverage: float
    disputed_claim_count: int
    disputed_claims_two_sided: int
    uncertainty_present: bool
    citations_count: int
    error_type: str | None = None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["cited_claim_ids"] = list(self.cited_claim_ids)
        return result


@dataclass(frozen=True)
class ResearchSynthesisEvaluationReport:
    schema_version: int
    created_at: str
    checkpoint_sha256: str
    dataset_sha256: str
    device: str
    total_cases: int
    valid_syntheses: int
    valid_synthesis_rate: float
    required_claim_coverage: float
    disputed_claim_compliance: float
    uncertainty_compliance: float
    total_citations: int
    results: tuple[ResearchSynthesisCaseResult, ...]

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["results"] = [item.to_dict() for item in self.results]
        return result

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def load_evaluation_cases(path: str | Path) -> tuple[ResearchSynthesisEvalCase, ...]:
    source = Path(path)
    if source.stat().st_size > MAX_DATASET_BYTES:
        raise ResearchSynthesisEvaluationError(
            f"Evaluation dataset exceeds {MAX_DATASET_BYTES} bytes."
        )
    cases: list[ResearchSynthesisEvalCase] = []
    seen_ids: set[str] = set()

    with source.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            if len(cases) >= MAX_CASES:
                raise ResearchSynthesisEvaluationError(
                    f"Evaluation dataset exceeds {MAX_CASES} cases."
                )
            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} is not valid JSON: {exc.msg}."
                ) from exc
            fields = {"id", "report", "required_claim_ids", "require_uncertainty"}
            if not isinstance(raw, Mapping):
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} must be a JSON object."
                )
            unknown, missing = set(raw) - fields, fields - set(raw)
            if unknown:
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} has unknown fields: {', '.join(sorted(map(str, unknown)))}."
                )
            if missing:
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} is missing fields: {', '.join(sorted(missing))}."
                )

            case_id = raw["id"]
            if not isinstance(case_id, str) or not case_id.strip() or len(case_id) > 96:
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} id must contain 1–96 characters."
                )
            if case_id in seen_ids:
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} repeats id {case_id!r}."
                )
            seen_ids.add(case_id)

            if not isinstance(raw["report"], Mapping):
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} report must be an object."
                )
            try:
                brief = build_evidence_brief(raw["report"], **DEFAULT_BRIEF_OPTIONS)
            except (TypeError, ValueError) as exc:
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} has an invalid evidence report: {exc}"
                ) from exc

            required = raw["required_claim_ids"]
            if (
                not isinstance(required, list)
                or len(required) > MAX_REQUIRED_CLAIMS
                or any(not isinstance(item, str) or not item for item in required)
            ):
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} required_claim_ids must be an array of up to {MAX_REQUIRED_CLAIMS} claim ids."
                )
            if len(set(required)) != len(required):
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} required_claim_ids contains duplicates."
                )
            available_claims = {claim.claim_id for claim in brief.claims}
            unknown_claims = set(required) - available_claims
            if unknown_claims:
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} requires unknown claim ids: {', '.join(sorted(unknown_claims))}."
                )
            if not isinstance(raw["require_uncertainty"], bool):
                raise ResearchSynthesisEvaluationError(
                    f"Line {line_number} require_uncertainty must be a boolean."
                )
            cases.append(ResearchSynthesisEvalCase(
                case_id=case_id,
                report=raw["report"],
                required_claim_ids=tuple(required),
                require_uncertainty=raw["require_uncertainty"],
            ))

    if not cases:
        raise ResearchSynthesisEvaluationError("Evaluation dataset contains no cases.")
    return tuple(cases)


def evaluate_cases(
    cases: Sequence[ResearchSynthesisEvalCase],
    generator: Callable[[str], str],
    *,
    checkpoint_sha256: str = "injected",
    dataset_sha256: str = "injected",
    device: str = "injected",
) -> ResearchSynthesisEvaluationReport:
    if not cases:
        raise ValueError("At least one evaluation case is required.")
    if not callable(generator):
        raise TypeError("generator must be callable.")

    results: list[ResearchSynthesisCaseResult] = []
    required_total = 0
    required_covered = 0
    disputed_total = 0
    disputed_compliant = 0
    uncertainty_total = 0
    uncertainty_compliant = 0
    total_citations = 0

    for case in cases:
        try:
            brief = build_evidence_brief(case.report, **DEFAULT_BRIEF_OPTIONS)
            raw = generator(build_evidence_synthesis_prompt(brief))
            synthesis = validate_evidence_synthesis(raw, brief)
            cited = tuple(dict.fromkeys(item.claim_id for item in synthesis.citations))
            cited_set = set(cited)
            required_total += len(case.required_claim_ids)
            required_covered += len(set(case.required_claim_ids) & cited_set)

            disputed_claims = [
                claim for claim in brief.claims
                if claim.verification_state == "disputed"
            ]
            disputed_total += len(disputed_claims)
            two_sided = 0
            for claim in disputed_claims:
                stances = {
                    item.stance for item in synthesis.citations
                    if item.claim_id == claim.claim_id
                }
                if {"supports", "contradicts"}.issubset(stances):
                    two_sided += 1
            disputed_compliant += two_sided

            if case.require_uncertainty:
                uncertainty_total += 1
                if synthesis.uncertainties:
                    uncertainty_compliant += 1
            total_citations += len(synthesis.citations)
            results.append(ResearchSynthesisCaseResult(
                case_id=case.case_id,
                valid_synthesis=True,
                cited_claim_ids=cited,
                required_claim_coverage=(
                    len(set(case.required_claim_ids) & cited_set)
                    / len(case.required_claim_ids)
                    if case.required_claim_ids else 1.0
                ),
                disputed_claim_count=len(disputed_claims),
                disputed_claims_two_sided=two_sided,
                uncertainty_present=bool(synthesis.uncertainties),
                citations_count=len(synthesis.citations),
            ))
        except Exception as exc:
            required_total += len(case.required_claim_ids)
            uncertainty_total += int(case.require_uncertainty)
            brief_claims = ()
            try:
                brief_claims = build_evidence_brief(
                    case.report, **DEFAULT_BRIEF_OPTIONS
                ).claims
            except Exception:
                pass
            disputed = sum(
                claim.verification_state == "disputed" for claim in brief_claims
            )
            disputed_total += disputed
            results.append(ResearchSynthesisCaseResult(
                case_id=case.case_id,
                valid_synthesis=False,
                cited_claim_ids=(),
                required_claim_coverage=0.0 if case.required_claim_ids else 1.0,
                disputed_claim_count=disputed,
                disputed_claims_two_sided=0,
                uncertainty_present=False,
                citations_count=0,
                error_type=type(exc).__name__,
                error=str(exc)[:500],
            ))

    total = len(results)
    valid = sum(item.valid_synthesis for item in results)
    return ResearchSynthesisEvaluationReport(
        schema_version=1,
        created_at=datetime.now(timezone.utc).isoformat(),
        checkpoint_sha256=checkpoint_sha256,
        dataset_sha256=dataset_sha256,
        device=device,
        total_cases=total,
        valid_syntheses=valid,
        valid_synthesis_rate=round(valid / total, 4),
        required_claim_coverage=round(
            required_covered / required_total if required_total else 1.0, 4
        ),
        disputed_claim_compliance=round(
            disputed_compliant / disputed_total if disputed_total else 1.0, 4
        ),
        uncertainty_compliance=round(
            uncertainty_compliant / uncertainty_total if uncertainty_total else 1.0, 4
        ),
        total_citations=total_citations,
        results=tuple(results),
    )


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    dataset_path: str | Path,
    *,
    device: str = "auto",
    max_new_tokens: int = 512,
) -> ResearchSynthesisEvaluationReport:
    cases = load_evaluation_cases(dataset_path)
    generator = OdinCheckpointTextGenerator(
        checkpoint_path,
        device=device,
        max_new_tokens=max_new_tokens,
    )
    return evaluate_cases(
        cases,
        generator,
        checkpoint_sha256=sha256_file(checkpoint_path),
        dataset_sha256=sha256_file(dataset_path),
        device=str(generator.device),
    )


def write_report(report: ResearchSynthesisEvaluationReport, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        temporary.write_text(report.to_json() + "\n", encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate local ODIN research synthesis on a held-out JSONL dataset."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--dataset",
        default="data/research_synthesis_eval.example.jsonl",
    )
    parser.add_argument("--output", default="runs/research-synthesis-eval.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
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
        print(f"ODIN research synthesis evaluation failed: {exc}", file=sys.stderr)
        return 2

    print(f"Cases: {report.total_cases}")
    print(f"Valid syntheses: {report.valid_syntheses}/{report.total_cases} ({report.valid_synthesis_rate:.1%})")
    print(f"Required-claim coverage: {report.required_claim_coverage:.1%}")
    print(f"Disputed-claim compliance: {report.disputed_claim_compliance:.1%}")
    print(f"Uncertainty compliance: {report.uncertainty_compliance:.1%}")
    print(f"Validated citations: {report.total_citations}")
    print(f"Report: {args.output}")
    print(
        "These metrics measure output structure and evidence-link compliance. "
        "They do not grade factual accuracy or reasoning quality."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
