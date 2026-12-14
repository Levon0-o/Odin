import json
import tempfile
import unittest
from pathlib import Path

from odin.research_synthesis_data import (
    ResearchSynthesisDatasetError,
    convert_research_synthesis_dataset,
)


def make_report(index, question=None):
    question = question or f"Does this synthetic report support conclusion {index}?"
    source_a = f"source-{index}-a"
    source_b = f"source-{index}-b"
    return {
        "report_id": f"report-{index}",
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
                "url": f"https://example.org/{index}/primary",
                "canonical_url": f"https://example.org/{index}/primary",
                "title": f"Primary source {index}",
                "publisher": "Example Institute",
                "author": "A. Author",
                "published_at": "2026-01-01",
                "retrieved_at": "2026-12-14T11:00:00+00:00",
                "lineage_key": f"lineage-{index}-a",
                "success": True,
            },
            {
                "source_id": source_b,
                "url": f"https://example.net/{index}/review",
                "canonical_url": f"https://example.net/{index}/review",
                "title": f"Independent review {index}",
                "publisher": "Example Review",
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
                "text": f"The evidence supports synthetic conclusion {index}.",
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
        "synthesis": "The original template output is deliberately not reused.",
        "limitations": ["The report is synthetic test material."],
        "confidence_summary": "Moderate; two independent sources agree.",
        "actions": [],
        "memory_persisted": False,
    }


def make_synthesis(report):
    claim_id = report["claims"][0]["claim_id"]
    sources = report["claims"][0]["supporting_source_ids"]
    return {
        "schema_version": 1,
        "question": report["question"],
        "answer": "The inspected evidence supports the stated conclusion.",
        "citations": [
            {"claim_id": claim_id, "evidence_id": "S1", "stance": "supports"},
            {"claim_id": claim_id, "evidence_id": "S2", "stance": "supports"},
        ],
        "uncertainties": ["The evidence is limited to the inspected material."],
        "limitations": ["This synthetic example is not real research."],
    }


class ResearchSynthesisDatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "candidates.jsonl"
        self.evaluation = self.root / "evaluation.jsonl"
        self.output = self.root / "instructions.jsonl"
        self.rows = [
            {
                "id": f"synthesis-{i:02d}",
                "source": "ODIN original synthetic fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
                "privacy_reviewed": True,
                "report": make_report(i),
                "synthesis": make_synthesis(make_report(i)),
            }
            for i in range(20)
        ]
        self.write_rows(self.source, self.rows)
        self.write_rows(self.evaluation, [{
            "id": "held-out-synthesis",
            "report": make_report(999, "Evaluate an unrelated held-out research question."),
        }])

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def write_rows(path, rows):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def test_converts_valid_records_to_assistant_only_instruction_data(self):
        report = convert_research_synthesis_dataset(
            self.source, self.output, evaluation_path=self.evaluation
        )
        records = [
            json.loads(line)
            for line in self.output.read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(report["record_count"], 20)
        self.assertEqual(len(records), 20)
        self.assertTrue(all(record["use_allowed"] is True for record in records))
        self.assertEqual(records[0]["messages"][0]["role"], "user")
        self.assertIn("untrusted data", records[0]["messages"][0]["content"])
        self.assertEqual(records[0]["messages"][1]["role"], "assistant")
        synthesis = json.loads(records[0]["messages"][1]["content"])
        self.assertEqual(synthesis["question"], self.rows[0]["report"]["question"])
        self.assertEqual(len(synthesis["citations"]), 2)

    def test_writes_hash_manifest_and_review_attestations(self):
        report = convert_research_synthesis_dataset(
            self.source, self.output, evaluation_path=self.evaluation
        )
        manifest_path = self.output.with_suffix(".jsonl.manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["output_sha256"], report["output_sha256"])
        self.assertEqual(manifest["evaluation_sha256"], report["evaluation_sha256"])
        self.assertEqual(manifest["privacy_reviewed_records"], 20)
        self.assertEqual(manifest["brief_options"]["max_sources"], 12)
        self.assertIn("does not independently", manifest["permission_notice"])

    def test_requires_training_permission_attestation(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["use_allowed"] = False
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "use_allowed"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )

    def test_requires_privacy_review_attestation(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["privacy_reviewed"] = False
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "privacy_reviewed"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )

    def test_rejects_bad_schema_and_duplicate_ids(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["unexpected"] = True
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "unknown fields"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )
        rows = [dict(row) for row in self.rows]
        rows[1]["id"] = rows[0]["id"]
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "repeats id"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )

    def test_rejects_invalid_report_and_unvalidated_citation(self):
        rows = [dict(row) for row in self.rows]
        rows[0]["synthesis"] = make_synthesis(rows[0]["report"])
        rows[0]["synthesis"]["citations"][0]["evidence_id"] = "S404"
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "invalid report or synthesis"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )

    def test_rejects_training_evaluation_question_overlap(self):
        rows = [dict(row) for row in self.rows]
        evaluation_question = "Evaluate an unrelated held-out research question."
        rows[0]["report"] = make_report(0, evaluation_question)
        rows[0]["synthesis"] = make_synthesis(rows[0]["report"])
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "overlaps the held-out"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )

    def test_rejects_duplicate_normalized_questions(self):
        rows = [dict(row) for row in self.rows]
        rows[1]["report"] = make_report(1, rows[0]["report"]["question"])
        rows[1]["synthesis"] = make_synthesis(rows[1]["report"])
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "duplicates a normalized"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )

    def test_refuses_overwrite_unless_explicit(self):
        convert_research_synthesis_dataset(
            self.source, self.output, evaluation_path=self.evaluation
        )
        with self.assertRaises(FileExistsError):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )
        overwritten = convert_research_synthesis_dataset(
            self.source, self.output, evaluation_path=self.evaluation, overwrite=True
        )
        self.assertEqual(overwritten["record_count"], 20)

    def test_rejects_path_collisions(self):
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "distinct"):
            convert_research_synthesis_dataset(
                self.source, self.output, evaluation_path=self.source
            )
        with self.assertRaisesRegex(ResearchSynthesisDatasetError, "distinct"):
            convert_research_synthesis_dataset(
                self.source, self.source, evaluation_path=self.evaluation
            )


if __name__ == "__main__":
    unittest.main()
