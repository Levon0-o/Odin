"""CLI entry point for ODIN autonomous research.

Example:
  python -m odin.research "Do birds count as living dinosaurs?" \\
      --searxng https://your-permitted-instance.example --limit 8
"""

from __future__ import annotations

import argparse
import json
import sys

from .research_engine import ResearchEngine, plan_research
from .research_memory import ResearchMemory
from .research_rate import ResearchAccessController
from .research_searxng import SearXNGProvider


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run ODIN's autonomous research pipeline on a question. "
            "Search snippets are never treated as evidence; pages are inspected."
        )
    )
    parser.add_argument("question", help="Research question to investigate.")
    parser.add_argument(
        "--searxng",
        required=True,
        help="Base URL of a permitted SearXNG instance with JSON format enabled.",
    )
    parser.add_argument(
        "--depth",
        choices=("shallow", "standard", "deep"),
        default=None,
        help="Force research depth instead of adaptive planning.",
    )
    parser.add_argument(
        "--max-inspect",
        type=int,
        default=None,
        help="Hard cap on successful page inspections.",
    )
    parser.add_argument(
        "--min-delay",
        type=float,
        default=1.0,
        help="Minimum seconds between requests to the same host (default: 1.0).",
    )
    parser.add_argument(
        "--ignore-robots",
        action="store_true",
        help="Do not consult robots.txt (not recommended).",
    )
    parser.add_argument(
        "--persist-memory",
        action="store_true",
        help="Optionally write inspected sources and claims to research memory.",
    )
    parser.add_argument(
        "--memory-db",
        default="data/odin_research.sqlite3",
        help="Path to research memory SQLite database.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the full JSON report to this file.",
    )
    parser.add_argument(
        "--plan-only",
        action="store_true",
        help="Print the adaptive plan and exit without network access.",
    )
    args = parser.parse_args(argv)

    if args.plan_only:
        plan = plan_research(args.question, force_depth=args.depth)
        print(json.dumps({
            "question": plan.question,
            "depth_label": plan.depth_label,
            "target_sources": plan.target_sources,
            "max_candidates": plan.max_candidates,
            "rationale": plan.rationale,
            "focus_terms": plan.focus_terms,
        }, indent=2))
        return 0

    provider = SearXNGProvider(args.searxng)
    access = ResearchAccessController(
        min_delay_seconds=args.min_delay,
        respect_robots=not args.ignore_robots,
    )
    memory = None
    if args.persist_memory:
        memory = ResearchMemory(args.memory_db)

    engine = ResearchEngine(
        provider,
        access=access,
        memory=memory,
        min_delay_seconds=args.min_delay,
        respect_robots=not args.ignore_robots,
    )

    try:
        report = engine.run(
            args.question,
            force_depth=args.depth,
            persist_memory=args.persist_memory,
            max_inspect=args.max_inspect,
        )
    finally:
        if memory is not None:
            memory.close()

    # Human-readable summary to stdout
    print(report.synthesis)
    print()
    print("Confidence:", report.confidence_summary)
    print(
        f"Discovered {report.candidates_discovered} candidates; "
        f"inspected {report.sources_successful}/{report.sources_inspected} pages; "
        f"{report.independent_lineages} independent lineage(s)."
    )
    if report.contradictions:
        print(f"Contradictions noted: {len(report.contradictions)}")
    print(f"Claims extracted: {len(report.claims)}")
    for claim in report.claims[:8]:
        print(f"  [{claim.verification_state}] {claim.text[:200]}")
    if report.limitations:
        print("Limitations:")
        for item in report.limitations:
            print(f"  - {item}")

    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(report.to_json())
        print(f"Full JSON report written to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
