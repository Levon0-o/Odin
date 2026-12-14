import unittest

import torch
import torch.nn.functional as F

from odin.config import ModelConfig
from odin.core.model import OdinModel


class AssistantMaskedLossTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = OdinModel(ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        ))
        self.model.eval()
        self.tokens = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.long)
        self.targets = torch.tensor([[2, 3, 4, 5, 6, 7]], dtype=torch.long)

    def test_masked_loss_averages_only_selected_assistant_targets(self):
        mask = torch.tensor([[False, False, True, True, False, True]])
        logits, _ = self.model(self.tokens)
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            self.targets.reshape(-1),
            reduction="none",
        )
        expected = per_token[mask.reshape(-1)].mean()

        _, actual = self.model(self.tokens, self.targets, loss_mask=mask)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=1e-6))

    def test_masked_loss_rejects_empty_masks(self):
        mask = torch.zeros_like(self.tokens, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "at least one target"):
            self.model(self.tokens, self.targets, loss_mask=mask)

    def test_masked_loss_rejects_shape_mismatch(self):
        mask = torch.ones((1, 5), dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "Loss mask shape"):
            self.model(self.tokens, self.targets, loss_mask=mask)

    def test_mask_is_not_allowed_without_targets(self):
        mask = torch.ones_like(self.tokens, dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "requires target"):
            self.model(self.tokens, loss_mask=mask)


if __name__ == "__main__":
    unittest.main()
