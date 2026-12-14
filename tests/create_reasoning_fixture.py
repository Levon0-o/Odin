"""Create deterministic synthetic reasoning examples for offline CI only."""
import json
import sys
from pathlib import Path


TASKS = [
    "Plan a small software update for a desktop application.",
    "Investigate an intermittent starting problem on a petrol vehicle.",
    "Compare backup options for a small office network.",
    "Prepare a safe workstation maintenance procedure.",
    "Review evidence for a public scientific question.",
    "Plan a defensive server configuration review for an owned system.",
    "Create a verification checklist for a data import pipeline.",
    "Analyze a recurring service availability incident.",
    "Prepare a test strategy for a command-line utility.",
    "Plan a reliable photo archive migration.",
    "Investigate a home network connectivity problem.",
    "Compare two approaches to a database migration.",
    "Plan a documentation refresh for an existing project.",
    "Investigate a failed scheduled backup.",
    "Design a repeatable quality check for a CSV export.",
    "Plan a safe update process for a small fleet of laptops.",
    "Compare two open-source monitoring approaches.",
    "Investigate an application crash after a recent update.",
    "Plan a staged migration between two storage locations.",
    "Review a proposed change to a local development environment.",
    "Create a test plan for a simple REST API.",
    "Investigate an unexplained increase in application latency.",
    "Plan a maintenance window for a small office router.",
    "Compare options for storing project build artifacts.",
    "Prepare a recovery checklist for a failed local database.",
    "Plan a code review for a new authentication feature.",
    "Investigate a printer connectivity fault on a local network.",
    "Create a reproducible benchmark for a data-processing script.",
    "Plan a version-control cleanup for an existing repository.",
    "Analyze a regression reported after a dependency update.",
]


def build_plan(task):
    return {
        "schema_version": 1,
        "task": task,
        "objective": "Produce a practical, evidence-based result and verify it against explicit criteria.",
        "acceptance_criteria": [
            "The plan addresses the requested task and its stated constraints.",
            "The final result includes verification and known limitations.",
        ],
        "steps": [
            {
                "id": "understand",
                "title": "Clarify the objective and constraints",
                "description": f"Identify the inputs, expected outcome, constraints, and unknowns for: {task}",
                "expected_output": "A concise problem statement and list of assumptions.",
                "kind": "understand",
                "depends_on": [],
            },
            {
                "id": "research",
                "title": "Gather relevant evidence",
                "description": "Inspect appropriate documentation, records, and reliable sources; record provenance and dates.",
                "expected_output": "A set of relevant evidence items with source references.",
                "kind": "research",
                "depends_on": ["understand"],
            },
            {
                "id": "analyze",
                "title": "Compare options and likely explanations",
                "description": "Compare the available evidence against the constraints, identify gaps, and state uncertainty.",
                "expected_output": "A reasoned recommendation or explanation linked to the evidence.",
                "kind": "analyze",
                "depends_on": ["research"],
            },
            {
                "id": "verify",
                "title": "Check the proposed result",
                "description": "Check the conclusion against each acceptance criterion and identify any unsupported assumptions.",
                "expected_output": "A verification record and list of unresolved limitations.",
                "kind": "verify",
                "depends_on": ["analyze"],
            },
            {
                "id": "deliver",
                "title": "Present the result and next actions",
                "description": "Summarize the result, supporting evidence, uncertainty, and safe next actions.",
                "expected_output": "A clear final response with evidence and limitations.",
                "kind": "deliver",
                "depends_on": ["verify"],
            },
        ],
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tests/create_reasoning_fixture.py OUTPUT_DIR")
    output_dir = Path(sys.argv[1])
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "reasoning-plans.jsonl"
    with output_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index, task in enumerate(TASKS):
            record = {
                "id": f"ci-reasoning-{index:02d}",
                "source": "ODIN synthetic CI fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
                "task": task,
                "plan": build_plan(task),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Created {len(TASKS)} synthetic CI examples: {output_path}")


if __name__ == "__main__":
    main()
