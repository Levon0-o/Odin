import tempfile
import unittest
from pathlib import Path

import torch

from odin.checkpoint import load_checkpoint, save_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.data import create_data_generator, get_batch
from odin.instruction_data import get_instruction_batch
from odin.optim import build_adamw_optimizer
from odin.train import _checkpoint_payload


class ReproducibleSamplerTests(unittest.TestCase):
    def setUp(self):
        self.tokens = torch.arange(256, dtype=torch.int32)

    def test_text_sampler_replays_exact_batch_from_saved_state(self):
        generator = create_data_generator(1234)
        get_batch(self.tokens, 3, 8, "cpu", generator=generator)
        saved_state = generator.get_state().clone()
        expected_x, expected_y = get_batch(
            self.tokens, 3, 8, "cpu", generator=generator
        )

        resumed = create_data_generator(999)
        resumed.set_state(saved_state)
        actual_x, actual_y = get_batch(
            self.tokens, 3, 8, "cpu", generator=resumed
        )
        self.assertTrue(torch.equal(actual_x, expected_x))
        self.assertTrue(torch.equal(actual_y, expected_y))

    def test_dedicated_sampler_does_not_consume_global_torch_rng(self):
        torch.manual_seed(55)
        before = torch.get_rng_state().clone()
        get_batch(
            self.tokens,
            4,
            8,
            "cpu",
            generator=create_data_generator(8),
        )
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_instruction_sampler_replays_exact_windows(self):
        data = torch.arange(32, dtype=torch.int32)
        target_mask = torch.zeros(32, dtype=torch.uint8)
        target_mask[[1, 5, 9, 13, 17, 21, 25]] = 1
        valid_starts = torch.tensor([0, 4, 8, 12, 16, 20], dtype=torch.long)
        generator = create_data_generator(77)

        get_instruction_batch(
            data, target_mask, valid_starts, 2, 4, "cpu", generator=generator
        )
        saved_state = generator.get_state().clone()
        expected = get_instruction_batch(
            data, target_mask, valid_starts, 3, 4, "cpu", generator=generator
        )

        resumed = create_data_generator(1)
        resumed.set_state(saved_state)
        actual = get_instruction_batch(
            data, target_mask, valid_starts, 3, 4, "cpu", generator=resumed
        )
        for expected_tensor, actual_tensor in zip(expected, actual):
            self.assertTrue(torch.equal(actual_tensor, expected_tensor))

    def test_instruction_sampler_rng_is_independent_from_global_rng(self):
        torch.manual_seed(19)
        before = torch.get_rng_state().clone()
        data = torch.arange(32, dtype=torch.int32)
        target_mask = torch.zeros(32, dtype=torch.uint8)
        target_mask[[1, 5, 9]] = 1
        valid_starts = torch.tensor([0, 4, 8], dtype=torch.long)
        get_instruction_batch(
            data, target_mask, valid_starts, 2, 4, "cpu",
            generator=create_data_generator(12),
        )
        self.assertTrue(torch.equal(torch.get_rng_state(), before))

    def test_checkpoint_round_trip_preserves_sampler_state(self):
        config = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        model = OdinModel(config)
        optimizer = build_adamw_optimizer(
            model, learning_rate=1e-3, weight_decay=0.0
        )
        generator = create_data_generator(42)
        get_batch(self.tokens, 2, 8, "cpu", generator=generator)

        payload = _checkpoint_payload(
            model=model,
            optimizer=optimizer,
            cfg=config,
            step=3,
            seed=42,
            device="cpu",
            dataset_info={"sha256": "fixture"},
            train_settings={"batch_size": 2},
            metrics={"train": 1.0, "validation": 1.1},
            parameter_count=sum(p.numel() for p in model.parameters()),
            run_id="sampler-test",
            tokenizer_data={"type": "fixture"},
            scaler=None,
            data_generator=generator,
        )

        with tempfile.TemporaryDirectory() as folder:
            checkpoint_path = Path(folder) / "sampler.pt"
            save_checkpoint(checkpoint_path, payload)
            loaded = load_checkpoint(checkpoint_path)
        self.assertTrue(torch.equal(
            loaded["training"]["data_rng_state"], generator.get_state()
        ))

        expected = get_batch(self.tokens, 2, 8, "cpu", generator=generator)
        resumed = create_data_generator(99)
        resumed.set_state(loaded["training"]["data_rng_state"])
        actual = get_batch(self.tokens, 2, 8, "cpu", generator=resumed)
        self.assertTrue(torch.equal(actual[0], expected[0]))
        self.assertTrue(torch.equal(actual[1], expected[1]))

    def test_generator_requires_integer_seed(self):
        with self.assertRaises(TypeError):
            create_data_generator(True)
        with self.assertRaises(TypeError):
            create_data_generator("42")


if __name__ == "__main__":
    unittest.main()
