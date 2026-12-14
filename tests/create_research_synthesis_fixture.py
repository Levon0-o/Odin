"""Create deterministic synthetic research-synthesis examples for offline CI."""
import json
import sys
from pathlib import Path


def build_report(index, question=None):
    question = question or f"Does the synthetic evidence support conclusion {index}?"
    source_a = f"synthetic-{index}-primary"
    source_b = f"synthetic-{index}-review"
    return {
        "report_id": f"synthetic-report-{index}",
        "question": question,
        "created_at": "2026-12-14T12:00:00+00:00",
        "plan": {"question": question, "depth_label": "standard"},
        "candidates_discovered": 2,
        "sources_inspected": 2,
        "sources_successful": 2,
        "independent_lineages": 2,
        "sources": [
            {
                "source_id": source_a,
                "url": f"https://example.org/ci/{index}/primary",
                "canonical_url": f"https://example.org/ci/{index}/primary",
                "title": f"Synthetic primary source {index}",
                "publisher": "ODIN CI fixture",
                "author": "Test author",
                "published_at": "2026-01-01",
                "retrieved_at": "2026-12-14T11:00:00+00:00",
                "lineage_key": f"lineage-{index}-a",
                "success": True,
            },
            {
                "source_id": source_b,
                "url": f"https://example.net/ci/{index}/review",
                "canonical_url": f"https://example.net/ci/{index}/review",
                "title": f"Synthetic independent review {index}",
                "publisher": "ODIN CI fixture",
                "author": "",
                "published_at": "2026-02-01",
                "retrieved_at": "2026-12-14T11:05:00+00:00",
                "lineage_key": f"lineage-{index}-b",
                "success": True,
            },
        ],
        "claims": [
            {
                "claim_id": f"claim-{index}",
                "text": f"The inspected sources support synthetic conclusion {index}.",
                "topic": "synthetic conclusion",
                "verification_state": "corroborated",
                "confidence_rationale": "Two independent inspected lineages support this statement.",
                "supporting_source_ids": [source_a, source_b],
                "contradicting_source_ids": [],
                "mentioning_source_ids": [],
                "excerpts": {
                    source_a: "The primary source supports the synthetic conclusion.",
                    source_b: "The independent review also supports the conclusion.",
                },
            }
        ],
        "contradictions": [],
        "synthesis": "Synthetic template output is deliberately not reused.",
        "limitations": ["Synthetic fixture; not real research."],
        "confidence_summary": "Moderate; two independent sources agree.",
        "actions": [],
        "memory_persisted": False,
    }


def build_synthesis(report):
    claim_id = report["claims"][0]["claim_id"]
    return {
        "schema_version": 1,
        "question": report["question"],
        "answer": "The inspected evidence supports the stated synthetic conclusion.",
        "citations": [
            {"claim_id": claim_id, "evidence_id": "S1", "stance": "supports"},
            {"claim_id": claim_id, "evidence_id": "S2", "stance": "supports"},
        ],
        "uncertainties": ["This conclusion is limited to the inspected material."],
        "limitations": ["Synthetic CI example; not a real-world finding."],
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python tests/create_research_synthesis_fixture.py OUTPUT_DIR")
    output_dir = Path(sys.argv[1])
    output_dir.mkdir(parents=True, exist_ok=True)
    training_path = output_dir / "research-synthesis-candidates.jsonl"
    evaluation_path = output_dir / "research-synthesis-evaluation.jsonl"

    with training_path.open("w", encoding="utf-8", newline="\n") as stream:
        for index in range(20):
            report = build_report(index)
            record = {
                "id": f"ci-synthesis-{index:02d}",
                "source": "ODIN synthetic CI fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
                "privacy_reviewed": True,
                "report": report,
                "synthesis": build_synthesis(report),
            }
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    evaluation_report = build_report(
        999,
        "Evaluate an unrelated held-out research synthesis question.",
    )
    evaluation = {
        "id": "ci-held-out-synthesis",
        "report": evaluation_report,
    }
    evaluation_path.write_text(
        json.dumps(evaluation, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Created 20 synthetic training examples: {training_path}")
    print(f"Created one held-out evaluation example: {evaluation_path}")


if __name__ == "__main__":
    main()
