import unittest

import torch

from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.profile import benchmark_training, summarize_step_times, validate_profile_output_path


class ProfileSummaryTests(unittest.TestCase):
    def test_summarize_step_times_reports_median_p95_and_throughput(self):
        report = summarize_step_times([0.1, 0.2, 0.3, 0.4], tokens_per_step=100)
        self.assertEqual(report["measured_steps"], 4)
        self.assertAlmostEqual(report["median_step_seconds"], 0.25)
        self.assertAlmostEqual(report["p95_step_seconds"], 0.4)
        self.assertAlmostEqual(report["median_tokens_per_second"], 400.0)
        self.assertEqual(report["estimated_tokens_per_day_at_median"], 34_560_000)

    def test_summarize_step_times_rejects_empty_or_invalid_values(self):
        with self.assertRaises(ValueError):
            summarize_step_times([], tokens_per_step=10)
        with self.assertRaises(ValueError):
            summarize_step_times([0.0], tokens_per_step=10)
        with self.assertRaises(ValueError):
            summarize_step_times([0.1], tokens_per_step=0)
        with self.assertRaises(TypeError):
            summarize_step_times([0.1], tokens_per_step=True)


class ProfileOutputPathTests(unittest.TestCase):
    def test_output_path_must_not_overwrite_a_protected_input(self):
        with self.assertRaisesRegex(ValueError, "must not overwrite"):
            validate_profile_output_path("data/train.txt", ["data/train.txt"])

    def test_output_path_is_resolved_and_returned(self):
        output = validate_profile_output_path("runs/profile.json", ["data/train.txt"])
        self.assertTrue(output.is_absolute())
        self.assertEqual(output.name, "profile.json")


class TrainingProfilerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.config = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        self.tokens = torch.arange(256, dtype=torch.long) % self.config.vocab_size

    def test_cpu_profile_runs_warmup_and_measurement_without_checkpointing(self):
        report = benchmark_training(
            self.config,
            self.tokens,
            device="cpu",
            batch_size=2,
            grad_accum_steps=2,
            warmup_steps=1,
            measure_steps=2,
            mixed_precision=True,
            activation_checkpointing=True,
            seed=19,
        )
        self.assertEqual(report["device"], "cpu")
        self.assertFalse(report["mixed_precision"])
        self.assertTrue(report["activation_checkpointing"])
        self.assertFalse(report["bfloat16"])
        self.assertEqual(report["precision_mode"], "fp32")
        expected_parameters = sum(
            parameter.numel() for parameter in OdinModel(self.config).parameters()
        )
        self.assertEqual(report["model"]["parameter_count"], expected_parameters)
        self.assertEqual(report["profile"]["measured_steps"], 2)
        self.assertEqual(report["batch"]["tokens_per_optimizer_step"], 32)
        self.assertGreater(report["profile"]["median_tokens_per_second"], 0)
        self.assertIsNone(report["memory"]["peak_cuda_allocated_bytes"])
    def test_profile_rejects_bfloat16_on_cpu(self):
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            benchmark_training(
                self.config,
                self.tokens,
                device="cpu",
                bfloat16=True,
            )

    def test_profile_rejects_non_boolean_activation_checkpointing(self):
        with self.assertRaises(TypeError):
            benchmark_training(
                self.config,
                self.tokens,
                device="cpu",
                activation_checkpointing=1,
            )

    def test_invalid_profile_settings_are_rejected_before_training(self):
        with self.assertRaises(ValueError):
            benchmark_training(
                self.config,
                self.tokens,
                device="cpu",
                batch_size=0,
            )
        with self.assertRaises(ValueError):
            benchmark_training(
                self.config,
                self.tokens,
                device="cpu",
                measure_steps=0,
            )
        with self.assertRaises(ValueError):
            benchmark_training(
                self.config,
                self.tokens,
                device="cpu",
                learning_rate=0,
            )


if __name__ == "__main__":
    unittest.main()
