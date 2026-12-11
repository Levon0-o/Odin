import tempfile
import unittest
from pathlib import Path

import torch

from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.data import get_batch, split_token_data
from odin.tokenizer import ByteTokenizer


class TokenizerTests(unittest.TestCase):
    def test_utf8_round_trip(self):
        tokenizer = ByteTokenizer()
        sample = "ODIN — autónomous system: こんにちは"
        self.assertEqual(tokenizer.decode(tokenizer.encode(sample)), sample)

    def test_all_byte_values_are_valid_tokens(self):
        tokenizer = ByteTokenizer()
        values = list(range(256))
        self.assertEqual(tokenizer.decode(values).encode("utf-8", errors="replace")[:1], b"\x00")


class DataTests(unittest.TestCase):
    def test_split_is_chronological_and_has_enough_context(self):
        tokens = torch.arange(100)
        train, validation = split_token_data(tokens, context_length=10, validation_fraction=0.2)
        self.assertEqual(len(train) + len(validation), 100)
        self.assertLess(train[-1].item(), validation[0].item())
        self.assertGreaterEqual(len(train), 11)
        self.assertGreaterEqual(len(validation), 11)

    def test_batches_are_shifted_by_one(self):
        tokens = torch.arange(30)
        x, y = get_batch(tokens, batch_size=4, context_length=6, device="cpu")
        self.assertEqual(tuple(x.shape), (4, 6))
        self.assertTrue(torch.equal(y[:, :-1], x[:, 1:]))
        self.assertTrue(torch.equal(y[:, 0], x[:, 0] + 1))

    def test_rejects_too_small_dataset(self):
        with self.assertRaises(ValueError):
            split_token_data(torch.arange(10), context_length=5)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.cfg = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=2,
            dropout=0.0,
        )
        self.model = OdinModel(self.cfg)

    def test_forward_shape_and_loss(self):
        tokens = torch.randint(0, self.cfg.vocab_size, (2, 8))
        logits, loss = self.model(tokens, tokens)
        self.assertEqual(tuple(logits.shape), (2, 8, self.cfg.vocab_size))
        self.assertTrue(torch.isfinite(loss).item())

    def test_loss_backpropagates(self):
        tokens = torch.randint(0, self.cfg.vocab_size, (2, 8))
        _, loss = self.model(tokens, tokens)
        loss.backward()
        self.assertIsNotNone(self.model.token_embedding.weight.grad)
        self.assertTrue(torch.isfinite(self.model.token_embedding.weight.grad).all().item())

    def test_causal_attention_hides_future_tokens(self):
        self.model.eval()
        first = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
        changed_future = first.clone()
        changed_future[0, 5:] = torch.tensor([20, 21, 22])
        logits_a, _ = self.model(first)
        logits_b, _ = self.model(changed_future)
        self.assertTrue(torch.allclose(logits_a[:, :5], logits_b[:, :5], atol=1e-6))

    def test_rejects_sequence_longer_than_context(self):
        tokens = torch.zeros((1, self.cfg.context_length + 1), dtype=torch.long)
        with self.assertRaises(ValueError):
            self.model(tokens)


if __name__ == "__main__":
    unittest.main()
