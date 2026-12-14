"""Synthesize a saved ODIN research report with a local checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from odin.reasoning_model import OdinCheckpointTextGenerator
from odin.research_evidence import DEFAULT_BRIEF_OPTIONS, ResearchSynthesisEngine


def _validate_distinct_paths(*paths: str | Path) -> None:
    resolved = [Path(path).expanduser().resolve() for path in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError(
            "Report, checkpoint, JSON output, and Markdown output paths must be distinct."
        )


def _write_text(path: str | Path, content: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        temporary.write_text(content, encoding="utf-8")
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Create an evidence-grounded synthesis from a saved ODIN research "
            "report using a local ODIN checkpoint."
        )
    )
    parser.add_argument("--report", required=True, help="ResearchEngine JSON report.")
    parser.add_argument("--checkpoint", required=True, help="Local ODIN checkpoint.")
    parser.add_argument("--output", default="runs/research-synthesis.json")
    parser.add_argument("--markdown-output", default="runs/research-synthesis.md")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-sources", type=int, default=DEFAULT_BRIEF_OPTIONS["max_sources"])
    parser.add_argument("--max-claims", type=int, default=DEFAULT_BRIEF_OPTIONS["max_claims"])
    parser.add_argument("--max-excerpt-chars", type=int, default=DEFAULT_BRIEF_OPTIONS["max_excerpt_chars"])
    parser.add_argument("--max-total-excerpt-chars", type=int, default=DEFAULT_BRIEF_OPTIONS["max_total_excerpt_chars"])
    args = parser.parse_args(argv)

    report_path = Path(args.report)
    try:
        _validate_distinct_paths(
            report_path,
            args.checkpoint,
            args.output,
            args.markdown_output,
        )
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if not isinstance(report, dict):
            raise ValueError("Research report root must be a JSON object.")

        generator = OdinCheckpointTextGenerator(
            args.checkpoint,
            device=args.device,
            max_new_tokens=args.max_new_tokens,
            min_new_tokens=32,
        )
        engine = ResearchSynthesisEngine(
            generator,
            brief_options={
                "max_sources": args.max_sources,
                "max_claims": args.max_claims,
                "max_excerpt_chars": args.max_excerpt_chars,
                "max_total_excerpt_chars": args.max_total_excerpt_chars,
            },
        )
        brief, synthesis = engine.synthesize(report)
        markdown = synthesis.render_markdown(brief)
        output_payload = {
            "brief": brief.to_dict(),
            "synthesis": synthesis.to_dict(),
            "rendered_markdown": markdown,
        }
        _write_text(
            args.output,
            json.dumps(output_payload, ensure_ascii=False, indent=2) + "\n",
        )
        _write_text(args.markdown_output, markdown + "\n")
    except (OSError, json.JSONDecodeError, TypeError, ValueError, RuntimeError) as exc:
        print(f"ODIN research synthesis failed: {exc}", file=sys.stderr)
        return 2

    print(f"Evidence sources: {len(brief.sources)}")
    print(f"Claims: {len(brief.claims)}")
    print(f"Validated citations: {len(synthesis.citations)}")
    print(f"Uncertainties reported: {len(synthesis.uncertainties)}")
    print(f"JSON report: {args.output}")
    print(f"Markdown report: {args.markdown_output}")
    print(
        "Citation integrity was validated. This does not independently prove "
        "that the generated answer is factually correct."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
