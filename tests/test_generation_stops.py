import unittest
from unittest.mock import patch

import torch

from odin.config import ModelConfig
from odin.core.model import OdinModel


class GenerationStopSequenceTests(unittest.TestCase):
    def setUp(self):
        self.model = OdinModel(ModelConfig(
            vocab_size=16,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        ))
        self.model.eval()

    def test_generation_stops_after_requested_token_sequence(self):
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        with patch("torch.multinomial", return_value=torch.tensor([[7]])):
            output = self.model.generate(
                prompt,
                max_new_tokens=5,
                top_k=None,
                stop_sequences=[[7]],
            )
        self.assertEqual(output[0].tolist(), [1, 2, 7])

    def test_batch_generation_still_works_without_stop_sequences(self):
        prompt = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        sampled = torch.tensor([[7], [8]])
        with patch("torch.multinomial", return_value=sampled):
            output = self.model.generate(
                prompt, max_new_tokens=1, top_k=None
            )
        self.assertEqual(tuple(output.shape), (2, 3))

    def test_stop_sequence_rejects_empty_or_out_of_range_ids(self):
        prompt = torch.tensor([[1, 2]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "cannot be empty"):
            self.model.generate(prompt, max_new_tokens=1, stop_sequences=[[]])
        with self.assertRaisesRegex(ValueError, "outside the vocabulary"):
            self.model.generate(prompt, max_new_tokens=1, stop_sequences=[[16]])

    def test_stop_sequences_require_single_prompt(self):
        prompt = torch.tensor([[1, 2], [3, 4]], dtype=torch.long)
        with self.assertRaisesRegex(ValueError, "batch size 1"):
            self.model.generate(prompt, max_new_tokens=1, stop_sequences=[[7]])


if __name__ == "__main__":
    unittest.main()
