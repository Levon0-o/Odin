import unittest

from odin.training_plan import build_training_config, calculate_training_plan


def sample_profile():
    return {
        "device": "cuda",
        "mixed_precision": True,
        "bfloat16": False,
        "activation_checkpointing": True,
        "model": {
            "vocab_size": 320,
            "context_length": 512,
            "d_model": 128,
            "n_heads": 4,
            "n_layers": 4,
            "dropout": 0.1,
        },
        "batch": {
            "micro_batch_size": 4,
            "gradient_accumulation_steps": 2,
            "effective_batch_size": 8,
            "tokens_per_optimizer_step": 4096,
        },
        "profile": {
            "median_step_seconds": 0.5,
            "p95_step_seconds": 0.6,
            "learning_rate": 0.0002,
            "weight_decay": 0.05,
            "gradient_clip": 1.0,
        },
    }


class TrainingPlanTests(unittest.TestCase):
    def test_epoch_target_calculates_steps_and_runtime(self):
        plan = calculate_training_plan(
            sample_profile(),
            train_tokens=10_000,
            target_epochs=2.0,
        )
        self.assertEqual(plan["target_steps"], 5)
        self.assertEqual(plan["planned_token_presentations"], 20_480)
        self.assertAlmostEqual(plan["equivalent_train_token_passes"], 2.048)
        self.assertAlmostEqual(plan["estimated_median_duration_seconds"], 2.5)
        self.assertAlmostEqual(plan["estimated_p95_duration_seconds"], 3.0)

    def test_token_target_rounds_up_to_full_optimizer_steps(self):
        plan = calculate_training_plan(
            sample_profile(),
            train_tokens=10_000,
            target_tokens=10_001,
        )
        self.assertEqual(plan["target_steps"], 3)
        self.assertEqual(plan["planned_token_presentations"], 12_288)
        self.assertGreaterEqual(
            plan["planned_token_presentations"],
            plan["requested_token_presentations"],
        )

    def test_explicit_step_target_is_preserved(self):
        plan = calculate_training_plan(
            sample_profile(),
            train_tokens=10_000,
            target_steps=17,
        )
        self.assertEqual(plan["target_steps"], 17)
        self.assertIsNone(plan["requested_token_presentations"])
        self.assertIsNone(plan["requested_equivalent_train_token_passes"])

    def test_exactly_one_target_is_required(self):
        with self.assertRaisesRegex(ValueError, "exactly one"):
            calculate_training_plan(sample_profile(), train_tokens=100)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            calculate_training_plan(
                sample_profile(),
                train_tokens=100,
                target_steps=10,
                target_epochs=1.0,
            )

    def test_inconsistent_profile_tokens_per_step_are_rejected(self):
        profile = sample_profile()
        profile["batch"]["tokens_per_optimizer_step"] = 100
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            calculate_training_plan(
                profile,
                train_tokens=10_000,
                target_steps=10,
            )

    def test_invalid_timing_and_targets_are_rejected(self):
        profile = sample_profile()
        profile["profile"]["p95_step_seconds"] = 0.1
        with self.assertRaisesRegex(ValueError, "p95_step_seconds"):
            calculate_training_plan(
                profile,
                train_tokens=10_000,
                target_steps=10,
            )
        with self.assertRaises(ValueError):
            calculate_training_plan(
                sample_profile(),
                train_tokens=10_000,
                target_epochs=0,
            )
        with self.assertRaises(ValueError):
            calculate_training_plan(
                sample_profile(),
                train_tokens=0,
                target_steps=10,
            )

    def test_training_config_carries_bfloat16_from_supported_cuda_profile(self):
        profile = sample_profile()
        profile["mixed_precision"] = False
        profile["bfloat16"] = True
        plan = calculate_training_plan(
            profile,
            train_tokens=10_000,
            target_steps=5,
        )
        result = build_training_config(
            {"warmup_steps": 1},
            profile,
            plan,
            validation_fraction=0.1,
        )
        self.assertFalse(result["mixed_precision"])
        self.assertTrue(result["bfloat16"])

    def test_training_config_rejects_precision_mode_mismatch(self):
        profile = sample_profile()
        profile["precision_mode"] = "bf16"
        with self.assertRaisesRegex(ValueError, "precision_mode does not match"):
            build_training_config(
                {"warmup_steps": 1},
                profile,
                {"target_steps": 5},
                validation_fraction=0.1,
            )

    def test_legacy_profile_without_precision_mode_infers_fp16(self):
        profile = sample_profile()
        profile["precision_mode"] = None
        plan = calculate_training_plan(
            profile,
            train_tokens=10_000,
            target_steps=5,
        )
        result = build_training_config(
            {"warmup_steps": 1},
            profile,
            plan,
            validation_fraction=0.1,
        )
        self.assertTrue(result["mixed_precision"])
        self.assertFalse(result["bfloat16"])

    def test_training_config_rejects_simultaneous_fp16_and_bf16(self):
        profile = sample_profile()
        profile["bfloat16"] = True
        with self.assertRaisesRegex(ValueError, "cannot enable FP16 and BF16 together"):
            build_training_config(
                {"warmup_steps": 1},
                profile,
                {"target_steps": 5},
                validation_fraction=0.1,
            )

    def test_training_config_rejects_bf16_profile_without_cuda(self):
        profile = sample_profile()
        profile["device"] = "cpu"
        profile["mixed_precision"] = False
        profile["bfloat16"] = True
        with self.assertRaisesRegex(ValueError, "only valid for a CUDA profile"):
            build_training_config(
                {"warmup_steps": 1},
                profile,
                {"target_steps": 5},
                validation_fraction=0.1,
            )

    def test_training_config_carries_activation_checkpointing_from_profile(self):
        profile = sample_profile()
        plan = calculate_training_plan(
            profile,
            train_tokens=10_000,
            target_steps=5,
        )
        result = build_training_config(
            {"warmup_steps": 1},
            profile,
            plan,
            validation_fraction=0.1,
        )
        self.assertTrue(result["activation_checkpointing"])

    def test_training_config_defaults_activation_checkpointing_to_disabled(self):
        profile = sample_profile()
        profile.pop("activation_checkpointing")
        result = build_training_config(
            {"warmup_steps": 1},
            profile,
            {"target_steps": 5},
            validation_fraction=0.1,
        )
        self.assertFalse(result["activation_checkpointing"])

    def test_training_config_rejects_non_boolean_activation_checkpointing(self):
        profile = sample_profile()
        profile["activation_checkpointing"] = "yes"
        with self.assertRaisesRegex(ValueError, "activation_checkpointing must be a boolean"):
            build_training_config(
                {"warmup_steps": 1},
                profile,
                {"target_steps": 5},
                validation_fraction=0.1,
            )

    def test_training_config_rejects_mixed_precision_on_cpu_profile(self):
        profile = sample_profile()
        profile["device"] = "cpu"
        with self.assertRaisesRegex(ValueError, "only valid for a CUDA profile"):
            build_training_config(
                {"warmup_steps": 1},
                profile,
                {"target_steps": 5},
                validation_fraction=0.1,
            )

    def test_training_config_rejects_invalid_optimizer_and_validation_settings(self):
        profile = sample_profile()
        profile["profile"]["learning_rate"] = 0.0
        with self.assertRaisesRegex(ValueError, "learning_rate"):
            build_training_config(
                {"warmup_steps": 1},
                profile,
                {"target_steps": 5},
                validation_fraction=0.1,
            )

        profile = sample_profile()
        with self.assertRaisesRegex(ValueError, "validation_fraction"):
            build_training_config(
                {"warmup_steps": 1},
                profile,
                {"target_steps": 5},
                validation_fraction=1.0,
            )

    def test_training_config_matches_measured_profile_and_plan(self):
        base = {
            "batch_size": 16,
            "grad_accum_steps": 2,
            "mixed_precision": False,
            "learning_rate": 0.0003,
            "min_learning_rate": 0.00003,
            "warmup_steps": 20,
            "lr_decay_steps": 300,
            "weight_decay": 0.1,
            "max_steps": 300,
            "validation_fraction": 0.1,
            "grad_clip": 1.0,
        }
        profile = sample_profile()
        plan = calculate_training_plan(
            profile,
            train_tokens=10_000,
            target_steps=5,
        )
        result = build_training_config(
            base,
            profile,
            plan,
            validation_fraction=0.2,
        )
        self.assertEqual(result["batch_size"], 4)
        self.assertEqual(result["grad_accum_steps"], 2)
        self.assertTrue(result["mixed_precision"])
        self.assertFalse(result["bfloat16"])
        self.assertEqual(result["learning_rate"], 0.0002)
        self.assertEqual(result["weight_decay"], 0.05)
        self.assertEqual(result["max_steps"], 5)
        self.assertEqual(result["lr_decay_steps"], 5)
        self.assertEqual(result["warmup_steps"], 4)
        self.assertEqual(result["validation_fraction"], 0.2)


if __name__ == "__main__":
    unittest.main()
