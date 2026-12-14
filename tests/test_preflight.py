import unittest

from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.preflight import (
    build_preflight_report,
    estimate_parameter_count,
    format_preflight_report,
)


class TrainingPreflightTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(
            vocab_size=64,
            context_length=16,
            d_model=32,
            n_heads=4,
            n_layers=2,
            dropout=0.0,
        )

    def test_parameter_estimate_matches_actual_model(self):
        model = OdinModel(self.config)
        actual = sum(parameter.numel() for parameter in model.parameters())
        self.assertEqual(estimate_parameter_count(self.config), actual)

    def test_report_calculates_effective_batch_and_tokens(self):
        report = build_preflight_report(
            self.config,
            batch_size=4,
            grad_accum_steps=3,
            target_steps=10,
            train_tokens=1000,
            validation_tokens=200,
        )
        self.assertEqual(report.effective_batch_size, 12)
        self.assertEqual(report.tokens_per_optimizer_step, 4 * 3 * 16)
        self.assertEqual(report.planned_token_presentations, 4 * 3 * 16 * 10)
        self.assertAlmostEqual(report.equivalent_train_token_passes, 1.92)
        self.assertEqual(report.fp32_training_state_bytes, report.parameter_count * 16)

    def test_report_format_discloses_memory_limitations(self):
        report = build_preflight_report(
            self.config, 2, 1, 5, 800, 200
        )
        rendered = format_preflight_report(report)
        self.assertIn("ODIN TRAINING PREFLIGHT", rendered)
        self.assertIn("activations, logits", rendered)
        self.assertIn("Minimum persistent FP32 training-state memory", rendered)

    def test_activation_checkpointing_is_reported_as_memory_compute_tradeoff(self):
        report = build_preflight_report(
            self.config, 2, 1, 5, 800, 200,
            activation_checkpointing=True,
        )
        self.assertTrue(report.activation_checkpointing)
        rendered = format_preflight_report(report)
        self.assertIn("Activation checkpointing: enabled", rendered)
        self.assertIn("recomputes Transformer blocks", rendered)
        self.assertIn("increases compute time", rendered)

    def test_activation_checkpointing_setting_requires_boolean(self):
        with self.assertRaises(TypeError):
            build_preflight_report(
                self.config, 2, 1, 5, 800, 200,
                activation_checkpointing=1,
            )

    def test_high_dataset_repetition_is_flagged(self):
        report = build_preflight_report(
            self.config, batch_size=8, grad_accum_steps=2,
            target_steps=100, train_tokens=100, validation_tokens=20,
        )
        self.assertIn("severe overfitting", format_preflight_report(report))

    def test_invalid_workload_is_rejected(self):
        with self.assertRaises(ValueError):
            build_preflight_report(self.config, 0, 1, 10, 100, 20)
        with self.assertRaises(ValueError):
            build_preflight_report(self.config, 1, 1, 10, 0, 20)
        with self.assertRaises(TypeError):
            build_preflight_report(self.config, True, 1, 10, 100, 20)


if __name__ == "__main__":
    unittest.main()
