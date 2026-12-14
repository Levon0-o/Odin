import json
import tempfile
import unittest
from pathlib import Path

from odin.reasoning import ReasoningEngine
from odin.reasoning_eval import (
    BenchmarkCase,
    BenchmarkFormatError,
    evaluate_cases,
    load_benchmark,
)


def valid_plan_for(task):
    kinds = (
        "understand", "research", "analyze", "compute",
        "execute", "verify", "deliver",
    )
    steps = []
    previous = None
    for index, kind in enumerate(kinds):
        step_id = f"step_{index}"
        steps.append({
            "id": step_id,
            "title": f"Step {index + 1}",
            "description": f"Perform the {kind} stage for this task.",
            "expected_output": f"An output from the {kind} stage.",
            "kind": kind,
            "depends_on": [previous] if previous else [],
        })
        previous = step_id
    return {
        "schema_version": 1,
        "task": task,
        "objective": "Produce a verified and clearly delivered result.",
        "acceptance_criteria": ["The plan covers the required work."],
        "steps": steps,
    }


def task_from_prompt(prompt):
    section = prompt.split("Task (JSON string):\n", 1)[1]
    encoded = section.split("\n\nPlan JSON:\n", 1)[0]
    return json.loads(encoded)


class BenchmarkLoadingTests(unittest.TestCase):
    def write_jsonl(self, rows):
        temp = tempfile.TemporaryDirectory()
        path = Path(temp.name) / "benchmark.jsonl"
        path.write_text(
            "\n".join(json.dumps(row) for row in rows) + "\n",
            encoding="utf-8",
        )
        self.addCleanup(temp.cleanup)
        return path

    def valid_row(self):
        return {
            "id": "test-case",
            "task": "Investigate a technical issue.",
            "required_kinds": ["understand", "research", "verify"],
            "min_steps": 3,
        }

    def test_loads_valid_jsonl(self):
        path = self.write_jsonl([self.valid_row()])
        cases = load_benchmark(path)
        self.assertEqual(len(cases), 1)
        self.assertEqual(cases[0].case_id, "test-case")
        self.assertEqual(cases[0].required_kinds, ("understand", "research", "verify"))

    def test_rejects_malformed_json(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "bad.jsonl"
        path.write_text('{"id":\n', encoding="utf-8")
        with self.assertRaises(BenchmarkFormatError):
            load_benchmark(path)

    def test_rejects_unknown_and_missing_fields(self):
        row = self.valid_row()
        row["unexpected"] = True
        with self.assertRaisesRegex(BenchmarkFormatError, "unknown fields"):
            load_benchmark(self.write_jsonl([row]))
        row = self.valid_row()
        del row["min_steps"]
        with self.assertRaisesRegex(BenchmarkFormatError, "missing fields"):
            load_benchmark(self.write_jsonl([row]))

    def test_rejects_duplicate_ids(self):
        row = self.valid_row()
        duplicate = dict(row)
        duplicate["task"] = "Another task."
        with self.assertRaisesRegex(BenchmarkFormatError, "repeats id"):
            load_benchmark(self.write_jsonl([row, duplicate]))

    def test_rejects_unsupported_or_duplicate_step_kinds(self):
        row = self.valid_row()
        row["required_kinds"] = ["magic"]
        with self.assertRaises(BenchmarkFormatError):
            load_benchmark(self.write_jsonl([row]))
        row = self.valid_row()
        row["required_kinds"] = ["verify", "verify"]
        with self.assertRaisesRegex(BenchmarkFormatError, "duplicates"):
            load_benchmark(self.write_jsonl([row]))

    def test_rejects_boolean_minimum_step_count(self):
        row = self.valid_row()
        row["min_steps"] = True
        with self.assertRaisesRegex(BenchmarkFormatError, "min_steps"):
            load_benchmark(self.write_jsonl([row]))

    def test_rejects_empty_benchmark(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = Path(temp.name) / "empty.jsonl"
        path.write_text("\n  \n", encoding="utf-8")
        with self.assertRaisesRegex(BenchmarkFormatError, "no test cases"):
            load_benchmark(path)


class BenchmarkEvaluationTests(unittest.TestCase):
    def test_metrics_distinguish_validity_from_structure_coverage(self):
        cases = (
            BenchmarkCase(
                "good",
                "Investigate a technical issue.",
                ("understand", "research", "verify", "deliver"),
                5,
            ),
            BenchmarkCase(
                "bad",
                "Return an invalid plan.",
                ("understand", "research", "verify"),
                4,
            ),
        )

        def generator(prompt):
            task = task_from_prompt(prompt)
            if task == "Return an invalid plan.":
                return '{"not":"a plan"}'
            return valid_plan_for(task)

        report = evaluate_cases(
            cases,
            ReasoningEngine(generator),
            checkpoint_sha256="checkpoint",
            dataset_sha256="dataset",
            device="cpu",
        )
        self.assertEqual(report.total_cases, 2)
        self.assertEqual(report.valid_plans, 1)
        self.assertEqual(report.valid_plan_rate, 0.5)
        self.assertEqual(report.minimum_step_compliance_rate, 0.5)
        self.assertEqual(report.required_kind_coverage, 0.5)
        self.assertEqual(report.required_kind_coverage_valid_only, 1.0)
        self.assertEqual(report.verification_rate, 0.5)
        self.assertEqual(report.delivery_rate, 0.5)
        self.assertFalse(report.results[1].valid_plan)
        self.assertIsNotNone(report.results[1].error_type)

    def test_report_serializes_to_json(self):
        cases = (
            BenchmarkCase("one", "Task one", ("understand", "verify", "deliver"), 3),
        )
        engine = ReasoningEngine(lambda prompt: valid_plan_for(task_from_prompt(prompt)))
        report = evaluate_cases(cases, engine)
        decoded = json.loads(report.to_json())
        self.assertEqual(decoded["schema_version"], 1)
        self.assertEqual(decoded["results"][0]["case_id"], "one")
        self.assertEqual(decoded["valid_plans"], 1)

    def test_rejects_empty_case_sequence(self):
        with self.assertRaisesRegex(ValueError, "At least one"):
            evaluate_cases((), ReasoningEngine(lambda _prompt: {}))


if __name__ == "__main__":
    unittest.main()
