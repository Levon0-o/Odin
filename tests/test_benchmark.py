import unittest

from odin.benchmark import benchmark_training
from odin.config import ModelConfig


class HardwareBenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.config = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )

    def test_cpu_benchmark_reports_throughput_and_recommendation(self):
        report = benchmark_training(
            self.config,
            [1, 2],
            steps=1,
            warmup_steps=0,
            grad_accum_steps=1,
            device="cpu",
        )
        self.assertEqual(report["benchmark"], "synthetic_training_step")
        self.assertEqual(report["hardware"]["device"], "cpu")
        self.assertEqual(len(report["results"]), 2)
        for result in report["results"]:
            self.assertEqual(result["status"], "ok")
            self.assertGreater(result["tokens_per_second"], 0)
            self.assertGreater(result["mean_step_seconds"], 0)
            self.assertIsNone(result["peak_cuda_memory_bytes"])
        self.assertIn(report["recommendation"]["fastest_micro_batch_size"], (1, 2))
        self.assertEqual(report["recommendation"]["largest_successful_micro_batch_size"], 2)

    def test_effective_batch_and_token_workload_include_gradient_accumulation(self):
        report = benchmark_training(
            self.config,
            [2],
            steps=1,
            warmup_steps=1,
            grad_accum_steps=3,
            device="cpu",
        )
        result = report["results"][0]
        self.assertEqual(result["effective_batch_size"], 6)
        self.assertEqual(result["tokens_per_optimizer_step"], 2 * 3 * 8)
        self.assertEqual(result["measured_steps"], 1)

    def test_empty_batch_size_list_is_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_training(self.config, [], device="cpu")

    def test_duplicate_batch_sizes_are_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_training(self.config, [1, 1], device="cpu")

    def test_non_integer_batch_size_is_rejected(self):
        with self.assertRaises(TypeError):
            benchmark_training(self.config, [1, True], device="cpu")

    def test_invalid_steps_are_rejected(self):
        with self.assertRaises(ValueError):
            benchmark_training(self.config, [1], steps=0, device="cpu")
        with self.assertRaises(ValueError):
            benchmark_training(self.config, [1], warmup_steps=-1, device="cpu")

    def test_mixed_precision_requires_cuda(self):
        with self.assertRaisesRegex(ValueError, "requires CUDA"):
            benchmark_training(
                self.config,
                [1],
                device="cpu",
                mixed_precision=True,
            )


if __name__ == "__main__":
    unittest.main()
