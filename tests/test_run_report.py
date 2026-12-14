import json
import tempfile
import unittest
from pathlib import Path

from odin.run_report import (
    RunReportError,
    load_metric_records,
    render_markdown,
    summarize_run,
)


def metric(run_id, step, train_loss, validation_loss, tokens_per_second, **extra):
    record = {
        "run_id": run_id,
        "step": step,
        "train_loss": train_loss,
        "validation_loss": validation_loss,
        "tokens_per_second": tokens_per_second,
        "mixed_precision": False,
        "bfloat16": False,
        "precision_mode": "fp32",
        "activation_checkpointing": False,
        "data_format": "shards",
        "session_tokens_seen": step * 256,
        "total_tokens_seen": step * 256,
        "peak_cuda_memory_mb": None,
        "gradient_norm": 0.8,
    }
    record.update(extra)
    return record


class RunReportTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.records = [
            metric("run-a", 1, 2.4, 2.5, 100.0, learning_rate=0.001),
            metric("run-a", 2, 1.8, 2.0, 120.0, learning_rate=0.0008),
            metric("run-a", 3, 1.5, 2.1, 110.0, learning_rate=0.0006),
        ]

    def write_metrics(self, records, name="metrics.jsonl"):
        path = self.root / name
        path.write_text(
            "".join(json.dumps(record) + "\n" for record in records),
            encoding="utf-8",
        )
        return path

    def test_summary_computes_best_validation_loss_and_generalization_gap(self):
        report = summarize_run(self.records)
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["run_id"], "run-a")
        self.assertEqual(report["first_step"], 1)
        self.assertEqual(report["last_step"], 3)
        self.assertEqual(report["loss"]["best_validation_step"], 2)
        self.assertEqual(report["loss"]["best_validation"], 2.0)
        self.assertAlmostEqual(report["loss"]["train_change"], -0.9)
        self.assertAlmostEqual(report["loss"]["validation_change"], -0.4)
        self.assertAlmostEqual(report["loss"]["validation_regression_from_best"], 0.1)
        self.assertAlmostEqual(report["loss"]["final_generalization_gap"], 0.6)
        self.assertAlmostEqual(report["throughput"]["median_tokens_per_second"], 110.0)
        self.assertEqual(report["throughput"]["p95_tokens_per_second"], 120.0)

    def test_latest_run_is_selected_by_default_and_explicit_run_can_be_selected(self):
        records = self.records + [
            metric("run-b", 1, 3.0, 3.1, 80.0),
            metric("run-b", 2, 2.8, 2.9, 90.0),
        ]
        latest = summarize_run(records)
        earlier = summarize_run(records, run_id="run-a")
        self.assertEqual(latest["run_id"], "run-b")
        self.assertEqual(latest["records_in_file"], 5)
        self.assertEqual(latest["records_in_run"], 2)
        self.assertEqual(earlier["run_id"], "run-a")
        self.assertEqual(earlier["records_in_run"], 3)

    def test_unknown_run_id_is_rejected(self):
        with self.assertRaisesRegex(RunReportError, "No metrics records found"):
            summarize_run(self.records, run_id="missing")

    def test_step_order_and_precision_drift_are_flagged(self):
        records = [
            metric("run-a", 2, 2.0, 2.1, 100.0),
            metric("run-a", 1, 1.8, 2.0, 110.0, mixed_precision=True,
                   bfloat16=False, precision_mode="fp16"),
        ]
        report = summarize_run(records)
        self.assertEqual(report["status"], "warning")
        self.assertEqual(len(report["warnings"]), 2)
        self.assertTrue(any("not strictly increasing" in item for item in report["warnings"]))
        self.assertTrue(any("Precision mode changed" in item for item in report["warnings"]))

    def test_activation_checkpointing_drift_is_flagged(self):
        records = [
            metric("run-a", 1, 2.0, 2.1, 100.0),
            metric("run-a", 2, 1.8, 1.9, 110.0, activation_checkpointing=True),
        ]
        report = summarize_run(records)
        self.assertEqual(report["status"], "warning")
        self.assertTrue(any("Activation checkpointing changed" in item for item in report["warnings"]))

    def test_legacy_metrics_without_precision_metadata_default_to_fp32(self):
        record = metric("legacy-run", 1, 2.0, 2.1, 100.0)
        record.pop("precision_mode")
        record.pop("bfloat16")
        record.pop("activation_checkpointing")
        path = self.write_metrics([record])
        loaded = load_metric_records(path)
        self.assertEqual(loaded[0]["precision_mode"], "fp32")
        self.assertFalse(loaded[0]["bfloat16"])
        self.assertFalse(loaded[0]["activation_checkpointing"])

    def test_loader_rejects_malformed_json_and_missing_fields(self):
        malformed = self.root / "malformed.jsonl"
        malformed.write_text(
            json.dumps(metric("run-x", 1, 2.0, 2.1, 100.0)) + "\\n{bad json\\n",
            encoding="utf-8",
        )
        with self.assertRaisesRegex(RunReportError, "invalid JSON"):
            load_metric_records(malformed)

        missing = self.root / "missing.jsonl"
        missing.write_text(json.dumps({"run_id": "x", "step": 1}) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(RunReportError, "train_loss"):
            load_metric_records(missing)

    def test_loader_rejects_non_finite_loss_and_inconsistent_precision(self):
        invalid_loss = self.write_metrics([
            metric("run-a", 1, float("nan"), 2.1, 100.0)
        ], "non-finite.jsonl")
        with self.assertRaisesRegex(RunReportError, "train_loss.*finite"):
            load_metric_records(invalid_loss)

        invalid_precision = self.write_metrics([
            metric("run-a", 1, 2.0, 2.1, 100.0, mixed_precision=False,
                   bfloat16=True, precision_mode="fp16")
        ], "precision.jsonl")
        with self.assertRaisesRegex(RunReportError, "precision_mode contradicts"):
            load_metric_records(invalid_precision)

    def test_markdown_report_contains_best_validation_and_interpretation(self):
        report = summarize_run(self.records)
        markdown = render_markdown(report)
        self.assertIn("Best validation loss: **2.00000** at step **2**", markdown)
        self.assertIn("final generalization gap", markdown)
        self.assertIn("Throughput and resources", markdown)
        self.assertIn("do not establish factual accuracy", markdown)


if __name__ == "__main__":
    unittest.main()
