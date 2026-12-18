import json
import tempfile
import unittest
from pathlib import Path

from odin.instruction_audit import build_audit_report, write_audit_report


class InstructionAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.dataset = self.root / "instructions.jsonl"
        self.tokenizer = self.root / "tokenizer.json"
        self.tokenizer.write_text(
            json.dumps({"type": "byte", "version": 1, "vocab_size": 256}),
            encoding="utf-8",
        )
        records = [
            {
                "id": f"example-{index}",
                "source": "ODIN synthetic test fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
                "messages": [
                    {"role": "system", "content": "Be clear."},
                    {"role": "user", "content": f"Question {index}?"},
                    {"role": "assistant", "content": f"Answer {index}."},
                ],
            }
            for index in range(20)
        ]
        self.dataset.write_text(
            "".join(json.dumps(item) + "\n" for item in records),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def test_audit_uses_training_loader_and_records_provenance(self):
        report = build_audit_report(
            self.dataset,
            self.tokenizer,
            context_length=16,
            validation_fraction=0.25,
            seed=7,
        )

        self.assertIn(report["status"], {"passed", "passed_with_warnings"})
        self.assertEqual(report["dataset"]["record_count"], 20)
        self.assertGreater(report["dataset"]["train_assistant_target_tokens"], 0)
        self.assertGreater(report["dataset"]["validation_assistant_target_tokens"], 0)
        self.assertEqual(len(report["dataset_sha256"]), 64)
        self.assertEqual(len(report["tokenizer_sha256"]), 64)
        self.assertIn("does not independently verify", report["permission_notice"])

    def test_audit_requires_an_explicit_existing_tokenizer(self):
        missing = self.root / "missing-tokenizer.json"
        with self.assertRaisesRegex(FileNotFoundError, "Tokenizer file not found"):
            build_audit_report(
                self.dataset,
                missing,
                context_length=16,
                validation_fraction=0.25,
                seed=7,
            )

    def test_report_writer_creates_parent_directory_atomically(self):
        report = build_audit_report(
            self.dataset,
            self.tokenizer,
            context_length=16,
            validation_fraction=0.25,
            seed=7,
        )
        destination = self.root / "nested" / "audit.json"

        write_audit_report(report, destination)

        payload = json.loads(destination.read_text(encoding="utf-8"))
        self.assertEqual(payload["dataset"]["record_count"], 20)
        self.assertFalse(destination.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
