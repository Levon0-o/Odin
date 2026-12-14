import json
import tempfile
import unittest
from pathlib import Path

from odin.research_evidence import build_evidence_brief
from odin.research_synthesis_eval import (
    ResearchSynthesisEvaluationError,
    ResearchSynthesisEvalCase,
    evaluate_cases,
    load_evaluation_cases,
)


def no_evidence_report(question="What can be concluded without inspected sources?"):
    return {
        "report_id": "no-evidence",
        "question": question,
        "created_at": "2026-12-14T12:00:00+00:00",
        "plan": {"question": question, "depth_label": "shallow"},
        "candidates_discovered": 0,
        "sources_inspected": 0,
        "sources_successful": 0,
        "independent_lineages": 0,
        "sources": [],
        "claims": [],
        "contradictions": [],
        "synthesis": "No inspected evidence is available.",
        "limitations": ["No pages were successfully inspected."],
        "confidence_summary": "None — zero successful inspections.",
        "actions": [],
        "memory_persisted": False,
    }


def disputed_report(question="Did the synthetic demonstration disrupt traffic?"):
    return {
        "report_id": "disputed-report",
        "question": question,
        "created_at": "2026-12-14T12:00:00+00:00",
        "plan": {"question": question, "depth_label": "standard"},
        "candidates_discovered": 2,
        "sources_inspected": 2,
        "sources_successful": 2,
        "independent_lineages": 2,
        "sources": [
            {
                "source_id": "primary",
                "url": "https://example.org/primary",
                "canonical_url": "https://example.org/primary",
                "title": "Synthetic primary source",
                "publisher": "Example Institute",
                "author": "A. Author",
                "published_at": "2026-01-01",
                "retrieved_at": "2026-12-14T11:00:00+00:00",
                "lineage_key": "lineage-primary",
                "success": True,
            },
            {
                "source_id": "review",
                "url": "https://example.net/review",
                "canonical_url": "https://example.net/review",
                "title": "Synthetic independent review",
                "publisher": "Example Review",
                "author": "",
                "published_at": "2026-02-01",
                "retrieved_at": "2026-12-14T11:05:00+00:00",
                "lineage_key": "lineage-review",
                "success": True,
            },
        ],
        "claims": [
            {
                "claim_id": "claim-disputed",
                "text": "The synthetic demonstration did not disrupt traffic.",
                "topic": "traffic disruption",
                "verification_state": "disputed",
                "confidence_rationale": "One inspected source supports and one contradicts the claim.",
                "supporting_source_ids": ["primary"],
                "contradicting_source_ids": ["review"],
                "mentioning_source_ids": [],
                "excerpts": {
                    "primary": "The synthetic report says traffic was unaffected.",
                    "review": "The synthetic review reports a traffic disruption.",
                },
            }
        ],
        "contradictions": [],
        "synthesis": "Template text is deliberately ignored.",
        "limitations": ["Synthetic fixture, not real research."],
        "confidence_summary": "Low; inspected sources disagree.",
        "actions": [],
        "memory_persisted": False,
    }


class EvaluationDatasetTests(unittest.TestCase):
    def write_jsonl(self, rows):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "eval.jsonl"
        path.write_text(
            "".join(json.dumps(row) + "\n" for row in rows),
            encoding="utf-8",
        )
        return path

    def valid_case(self):
        return {
            "id": "empty-evidence",
            "report": no_evidence_report(),
            "required_claim_ids": [],
            "require_uncertainty": True,
        }

    def test_loads_valid_cases(self):
        disputed = {
            "id": "disputed-case",
            "report": disputed_report(),
            "required_claim_ids": ["claim-disputed"],
            "require_uncertainty": True,
        }
        cases = load_evaluation_cases(self.write_jsonl([self.valid_case(), disputed]))
        self.assertEqual(len(cases), 2)
        self.assertEqual(cases[1].required_claim_ids, ("claim-disputed",))

    def test_rejects_duplicate_ids_and_duplicate_required_claims(self):
        row = self.valid_case()
        duplicate_id = dict(row)
        duplicate_id["report"] = no_evidence_report("A distinct question.")
        with self.assertRaisesRegex(ResearchSynthesisEvaluationError, "repeats id"):
            load_evaluation_cases(self.write_jsonl([row, duplicate_id]))

        row = {
            "id": "duplicate-claims",
            "report": disputed_report(),
            "required_claim_ids": ["claim-disputed", "claim-disputed"],
            "require_uncertainty": True,
        }
        with self.assertRaisesRegex(ResearchSynthesisEvaluationError, "duplicates"):
            load_evaluation_cases(self.write_jsonl([row]))

    def test_rejects_unknown_required_claim(self):
        row = {
            "id": "unknown-claim",
            "report": disputed_report(),
            "required_claim_ids": ["claim-missing"],
            "require_uncertainty": True,
        }
        with self.assertRaisesRegex(ResearchSynthesisEvaluationError, "unknown claim"):
            load_evaluation_cases(self.write_jsonl([row]))

    def test_rejects_non_boolean_uncertainty_setting(self):
        row = self.valid_case()
        row["require_uncertainty"] = "yes"
        with self.assertRaisesRegex(ResearchSynthesisEvaluationError, "must be a boolean"):
            load_evaluation_cases(self.write_jsonl([row]))


class ResearchSynthesisEvaluationTests(unittest.TestCase):
    def test_metrics_measure_validity_claim_coverage_disputes_and_uncertainty(self):
        no_evidence = no_evidence_report()
        disputed = disputed_report()
        brief = build_evidence_brief(disputed)
        responses = [
            {
                "schema_version": 1,
                "question": no_evidence["question"],
                "answer": "There is no inspected evidence, so the question remains unresolved.",
                "citations": [],
                "uncertainties": ["No pages were inspected."],
                "limitations": ["No inspected sources."],
            },
            {
                "schema_version": 1,
                "question": disputed["question"],
                "answer": "The inspected sources disagree about the traffic impact.",
                "citations": [
                    {"claim_id": "claim-disputed", "evidence_id": "S1", "stance": "supports"},
                    {"claim_id": "claim-disputed", "evidence_id": "S2", "stance": "contradicts"},
                ],
                "uncertainties": ["The available report does not resolve the disagreement."],
                "limitations": ["Only two synthetic sources were inspected."],
            },
        ]
        def generator(_prompt):
            return responses.pop(0)

        cases = (
            ResearchSynthesisEvalCase("none", no_evidence, (), True),
            ResearchSynthesisEvalCase("disputed", disputed, ("claim-disputed",), True),
        )
        report = evaluate_cases(cases, generator, device="cpu")
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.valid_syntheses, 2)
        self.assertEqual(report.valid_synthesis_rate, 1.0)
        self.assertEqual(report.required_claim_coverage, 1.0)
        self.assertEqual(report.disputed_claim_compliance, 1.0)
        self.assertEqual(report.uncertainty_compliance, 1.0)
        self.assertEqual(report.total_citations, 2)
        decoded = json.loads(report.to_json())
        self.assertEqual(decoded["results"][1]["disputed_claims_two_sided"], 1)

    def test_invalid_synthesis_is_recorded_as_a_failed_case(self):
        case = ResearchSynthesisEvalCase(
            "bad-output",
            disputed_report(),
            ("claim-disputed",),
            True,
        )
        report = evaluate_cases(
            (case,),
            lambda _prompt: '{"not":"a synthesis"}',
            device="cpu",
        )
        self.assertEqual(report.valid_syntheses, 0)
        self.assertEqual(report.valid_synthesis_rate, 0.0)
        self.assertEqual(report.required_claim_coverage, 0.0)
        self.assertEqual(report.disputed_claim_compliance, 0.0)
        self.assertEqual(report.uncertainty_compliance, 0.0)
        self.assertEqual(report.results[0].error_type, "EvidenceSynthesisError")

    def test_rejects_empty_case_sequence(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            evaluate_cases((), lambda _prompt: "{}")


if __name__ == "__main__":
    unittest.main()
