import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from odin.lr_sweep import (
    build_trial_training_config,
    parse_learning_rates,
    run_learning_rate_sweep,
)
from odin.tokenizer import ByteTokenizer


class LearningRateParsingTests(unittest.TestCase):
    def test_parses_multiple_positive_rates(self):
        self.assertEqual(
            parse_learning_rates("1e-4, 2e-4,3e-4"),
            [1e-4, 2e-4, 3e-4],
        )

    def test_rejects_one_rate(self):
        with self.assertRaises(Exception):
            parse_learning_rates("1e-4")

    def test_rejects_duplicate_rates(self):
        with self.assertRaises(Exception):
            parse_learning_rates("1e-4,0.0001")

    def test_rejects_nonfinite_or_nonpositive_rates(self):
        for value in ("0,1e-4", "-1e-4,1e-4", "nan,1e-4", "inf,1e-4"):
            with self.subTest(value=value):
                with self.assertRaises(Exception):
                    parse_learning_rates(value)


class TrialConfigTests(unittest.TestCase):
    def setUp(self):
        self.base = {
            "batch_size": 2,
            "grad_accum_steps": 3,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "warmup_steps": 50,
            "lr_decay_steps": 2000,
            "max_steps": 2000,
            "seed": 42,
        }

    def test_scales_minimum_rate_and_preserves_other_training_settings(self):
        result = build_trial_training_config(self.base, 1e-4)
        self.assertEqual(result["learning_rate"], 1e-4)
        self.assertAlmostEqual(result["min_learning_rate"], 1e-5)
        self.assertEqual(result["batch_size"], 2)
        self.assertEqual(result["grad_accum_steps"], 3)
        self.assertEqual(result["warmup_steps"], 50)
        self.assertEqual(self.base["learning_rate"], 3e-4)

    def test_step_override_scales_warmup_and_decay_horizon(self):
        result = build_trial_training_config(self.base, 2e-4, steps=400)
        self.assertEqual(result["max_steps"], 400)
        self.assertEqual(result["lr_decay_steps"], 400)
        self.assertEqual(result["warmup_steps"], 10)

    def test_single_step_override_has_valid_zero_warmup(self):
        result = build_trial_training_config(self.base, 2e-4, steps=1)
        self.assertEqual(result["warmup_steps"], 0)
        self.assertEqual(result["lr_decay_steps"], 1)

    def test_rejects_invalid_base_schedule(self):
        with self.assertRaises(ValueError):
            build_trial_training_config(
                {**self.base, "min_learning_rate": 4e-4}, 1e-4
            )


class LearningRateSweepTests(unittest.TestCase):
    def _write_inputs(self, root):
        data = root / "train.txt"
        data.write_text("ODIN training corpus. " * 20, encoding="utf-8")
        evaluation = root / "heldout.txt"
        evaluation.write_text("Independent held-out evaluation document.", encoding="utf-8")

        model_config = root / "model.json"
        model_config.write_text(json.dumps({
            "vocab_size": 256,
            "context_length": 4,
            "d_model": 8,
            "n_heads": 2,
            "n_layers": 1,
            "dropout": 0.0,
            "rope_theta": 10000.0,
        }), encoding="utf-8")

        training_config = root / "training.json"
        training_config.write_text(json.dumps({
            "batch_size": 1,
            "grad_accum_steps": 1,
            "mixed_precision": False,
            "learning_rate": 3e-4,
            "min_learning_rate": 3e-5,
            "warmup_steps": 0,
            "lr_decay_steps": 2,
            "max_steps": 2,
            "weight_decay": 0.1,
            "eval_interval": 1,
            "eval_iters": 1,
            "validation_fraction": 0.2,
            "grad_clip": 1.0,
            "seed": 42,
        }), encoding="utf-8")

        tokenizer = root / "tokenizer.json"
        tokenizer.write_text(
            json.dumps(ByteTokenizer().to_dict()),
            encoding="utf-8",
        )
        return data, evaluation, model_config, training_config, tokenizer

    def test_runs_matched_trials_and_selects_lowest_independent_bpb(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, evaluation, model_config, training_config, tokenizer = self._write_inputs(root)
            output_dir = root / "sweep"
            commands = []
            evaluated_checkpoints = []

            def fake_runner(command, check=False):
                commands.append(command)
                checkpoint = Path(command[command.index("--checkpoint") + 1])
                metrics = Path(command[command.index("--metrics") + 1])
                expected_step = int(command[command.index("--steps") + 1])
                checkpoint.write_bytes(b"mock checkpoint")
                metrics.write_text(json.dumps({
                    "step": expected_step,
                    "train_loss": 1.2,
                    "validation_loss": 1.3,
                    "learning_rate": 1e-4,
                    "tokens_per_second": 120.0,
                    "steps_per_second": 2.0,
                    "peak_cuda_memory_mb": None,
                    "elapsed_seconds": 1.0,
                    "total_tokens_seen": 64,
                    "session_tokens_seen": 64,
                }) + "\n", encoding="utf-8")
                return SimpleNamespace(returncode=0)

            def fake_evaluator(checkpoint, documents, **kwargs):
                evaluated_checkpoints.append(Path(checkpoint))
                score = 1.5 if len(evaluated_checkpoints) == 1 else 1.2
                self.assertEqual(len(documents), 1)
                self.assertEqual(kwargs["device"], "cpu")
                self.assertEqual(kwargs["context_mode"], "bytes")
                return {"aggregate_bits_per_byte": score, "documents": 1}

            report = run_learning_rate_sweep(
                data=data,
                model_config=model_config,
                training_config=training_config,
                tokenizer=tokenizer,
                evaluation_data=[evaluation],
                output_dir=output_dir,
                learning_rates=[1e-4, 2e-4],
                steps=2,
                seed=7,
                device="cpu",
                context_mode="bytes",
                byte_context=32,
                runner=fake_runner,
                evaluator=fake_evaluator,
            )

            self.assertEqual(len(commands), 2)
            self.assertEqual(len(evaluated_checkpoints), 2)
            self.assertEqual([item["status"] for item in report["trials"]], [
                "completed", "completed"
            ])
            self.assertEqual(report["seed"], 7)
            self.assertEqual(report["target_steps"], 2)
            self.assertEqual(report["selection"]["best_trial_index"], 2)
            self.assertEqual(report["selection"]["best_learning_rate"], 2e-4)
            self.assertLess(report["trials"][1]["difference_vs_first_percent"], 0)
            self.assertTrue((output_dir / "report.json").is_file())

            first_config = json.loads(
                Path(report["trials"][0]["training_config"]).read_text(encoding="utf-8")
            )
            second_config = json.loads(
                Path(report["trials"][1]["training_config"]).read_text(encoding="utf-8")
            )
            self.assertEqual(first_config["seed"], second_config["seed"])
            self.assertEqual(first_config["batch_size"], second_config["batch_size"])
            self.assertEqual(first_config["learning_rate"], 1e-4)
            self.assertAlmostEqual(first_config["min_learning_rate"], 1e-5)
            self.assertEqual(second_config["learning_rate"], 2e-4)
            self.assertAlmostEqual(second_config["min_learning_rate"], 2e-5)

    def test_rejects_training_data_as_its_own_evaluation_set(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, _, model_config, training_config, tokenizer = self._write_inputs(root)
            with self.assertRaisesRegex(ValueError, "separate from the training corpus"):
                run_learning_rate_sweep(
                    data=data,
                    model_config=model_config,
                    training_config=training_config,
                    tokenizer=tokenizer,
                    evaluation_data=[data],
                    output_dir=root / "sweep",
                    learning_rates=[1e-4, 2e-4],
                    device="cpu",
                )

    def test_rejects_nonempty_output_directory_without_overwriting_it(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, evaluation, model_config, training_config, tokenizer = self._write_inputs(root)
            output_dir = root / "sweep"
            output_dir.mkdir()
            existing = output_dir / "keep.txt"
            existing.write_text("preserve", encoding="utf-8")

            with self.assertRaises(FileExistsError):
                run_learning_rate_sweep(
                    data=data,
                    model_config=model_config,
                    training_config=training_config,
                    tokenizer=tokenizer,
                    evaluation_data=[evaluation],
                    output_dir=output_dir,
                    learning_rates=[1e-4, 2e-4],
                    device="cpu",
                )
            self.assertEqual(existing.read_text(encoding="utf-8"), "preserve")


if __name__ == "__main__":
    unittest.main()
