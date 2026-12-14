import json
import tempfile
import unittest
from pathlib import Path

from odin.reasoning import validate_plan
from odin.reasoning_data import (
    ReasoningDatasetError,
    convert_reasoning_dataset,
)


def valid_plan(task):
    return {
        "schema_version": 1,
        "task": task,
        "objective": "Produce a checked and useful result.",
        "acceptance_criteria": [
            "The plan addresses the task.",
            "The result includes verification.",
        ],
        "steps": [
            {"id": "understand", "title": "Understand the task",
             "description": "Identify the objective, inputs, and constraints.",
             "expected_output": "A concise task statement.",
             "kind": "understand", "depends_on": []},
            {"id": "analyze", "title": "Analyze requirements",
             "description": "Break the task into evidence-backed work.",
             "expected_output": "An ordered analysis.",
             "kind": "analyze", "depends_on": ["understand"]},
            {"id": "verify", "title": "Verify the result",
             "description": "Check the proposed result against the criteria.",
             "expected_output": "A verification note.",
             "kind": "verify", "depends_on": ["analyze"]},
            {"id": "deliver", "title": "Deliver the result",
             "description": "Present the result and remaining limitations.",
             "expected_output": "A final response.",
             "kind": "deliver", "depends_on": ["verify"]},
        ],
    }


class ReasoningDatasetConversionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.source = self.root / "plans.jsonl"
        self.output = self.root / "instructions.jsonl"
        self.evaluation = self.root / "evaluation.jsonl"
        self.tasks = [
            "Plan a small software update.",
            "Investigate an intermittent vehicle fault.",
            "Compare backup options for a small office.",
            "Prepare a safe workstation maintenance plan.",
            "Review a public research question.",
            "Plan a documented server configuration review.",
            "Create a verification checklist for a data import.",
            "Analyze a recurring service availability issue.",
            "Prepare a test strategy for a command-line utility.",
            "Plan a reliable photo archive migration.",
            "Investigate a home network connectivity problem.",
            "Compare two approaches to a database migration.",
        ]
        rows = [
            {
                "id": f"plan-{i:02d}",
                "source": "ODIN original synthetic fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
                "task": task,
                "plan": valid_plan(task),
            }
            for i, task in enumerate(self.tasks)
        ]
        self.write_rows(self.source, rows)
        self.write_rows(self.evaluation, [{
            "id": "held-out",
            "task": "Evaluate a new unrelated deployment incident.",
            "required_kinds": ["understand", "research", "verify", "deliver"],
            "min_steps": 4,
        }])

    def tearDown(self):
        self.temp.cleanup()

    @staticmethod
    def write_rows(path, rows):
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
        )

    def test_converts_valid_examples_to_assistant_only_instruction_records(self):
        report = convert_reasoning_dataset(
            self.source, self.output, evaluation_path=self.evaluation
        )
        records = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(report["record_count"], len(self.tasks))
        self.assertEqual(len(records), len(self.tasks))
        self.assertEqual(records[0]["use_allowed"], True)
        self.assertEqual(records[0]["messages"][0]["role"], "user")
        self.assertIn("JSON Schema:", records[0]["messages"][0]["content"])
        self.assertEqual(records[0]["messages"][1]["role"], "assistant")
        decoded_plan = validate_plan(records[0]["messages"][1]["content"])
        self.assertEqual(decoded_plan.task, self.tasks[0])

    def test_writes_hash_manifest_and_permission_notice(self):
        report = convert_reasoning_dataset(
            self.source, self.output, evaluation_path=self.evaluation
        )
        manifest_path = self.output.with_suffix(".jsonl.manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["output_sha256"], report["output_sha256"])
        self.assertEqual(manifest["evaluation_sha256"], report["evaluation_sha256"])
        self.assertIn("does not independently", manifest["permission_notice"])
        self.assertEqual(manifest["record_count"], len(self.tasks))

    def test_rejects_unconfirmed_training_use(self):
        rows = [json.loads(line) for line in self.source.read_text(encoding="utf-8").splitlines()]
        rows[0]["use_allowed"] = False
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "use_allowed"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)

    def test_rejects_missing_or_unknown_fields(self):
        rows = [json.loads(line) for line in self.source.read_text(encoding="utf-8").splitlines()]
        rows[0]["extra"] = "not accepted"
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "unknown fields"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)
        rows[0].pop("extra")
        rows[0].pop("license")
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "missing fields"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)

    def test_rejects_invalid_plan_and_task_mismatch(self):
        rows = [json.loads(line) for line in self.source.read_text(encoding="utf-8").splitlines()]
        rows[0]["plan"]["task"] = "a different task"
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "invalid plan"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)

    def test_rejects_reserved_assistant_end_marker_in_plan_text(self):
        rows = [json.loads(line) for line in self.source.read_text(encoding="utf-8").splitlines()]
        rows[0]["plan"]["steps"][0]["description"] = (
            "Do not include the reserved token <|assistant_end|> in a plan."
        )
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "reserved assistant end marker"):
            convert_reasoning_dataset(
                self.source, self.output, evaluation_path=self.evaluation
            )

    def test_rejects_duplicate_ids_and_duplicate_tasks(self):
        rows = [json.loads(line) for line in self.source.read_text(encoding="utf-8").splitlines()]
        rows[1]["id"] = rows[0]["id"]
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "repeats id"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)
        rows[1]["id"] = "different-id"
        rows[1]["task"] = rows[0]["task"]
        rows[1]["plan"] = valid_plan(rows[1]["task"])
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "duplicates a normalized task"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)

    def test_rejects_train_evaluation_task_overlap(self):
        rows = [json.loads(line) for line in self.source.read_text(encoding="utf-8").splitlines()]
        rows[0]["task"] = "Evaluate a new unrelated deployment incident."
        rows[0]["plan"] = valid_plan(rows[0]["task"])
        self.write_rows(self.source, rows)
        with self.assertRaisesRegex(ReasoningDatasetError, "overlaps the held-out"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)

    def test_refuses_to_overwrite_unless_explicit(self):
        convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)
        with self.assertRaises(FileExistsError):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)
        replaced = convert_reasoning_dataset(
            self.source, self.output, evaluation_path=self.evaluation, overwrite=True
        )
        self.assertEqual(replaced["record_count"], len(self.tasks))

    def test_input_and_output_must_be_distinct(self):
        with self.assertRaisesRegex(ReasoningDatasetError, "must not be"):
            convert_reasoning_dataset(self.source, self.source, evaluation_path=self.evaluation)

        manifest_collision = self.output.with_suffix(self.output.suffix + ".manifest.json")
        manifest_collision.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ReasoningDatasetError, "must not be"):
            convert_reasoning_dataset(
                manifest_collision,
                self.output,
                evaluation_path=self.evaluation,
            )

    def test_evaluation_path_must_be_valid_and_distinct(self):
        with self.assertRaises(FileNotFoundError):
            convert_reasoning_dataset(
                self.source, self.output, evaluation_path=self.root / "missing.jsonl"
            )
        with self.assertRaisesRegex(ReasoningDatasetError, "must be distinct"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.source)

    def test_rejects_empty_dataset(self):
        self.source.write_text("\n \n", encoding="utf-8")
        with self.assertRaisesRegex(ReasoningDatasetError, "empty"):
            convert_reasoning_dataset(self.source, self.output, evaluation_path=self.evaluation)


if __name__ == "__main__":
    unittest.main()
