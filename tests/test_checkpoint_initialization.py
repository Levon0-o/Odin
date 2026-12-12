import tempfile
import unittest
from pathlib import Path

import torch

from odin.checkpoint import save_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.tokenizer import ByteTokenizer
from odin.train import initialize_model_weights


class CheckpointInitializationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name) / "pretrained.pt"
        self.config = ModelConfig(
            vocab_size=256,
            context_length=8,
            d_model=16,
            n_heads=4,
            n_layers=1,
            dropout=0.0,
        )
        torch.manual_seed(10)
        self.source_model = OdinModel(self.config)
        self.tokenizer = ByteTokenizer().to_dict()
        save_checkpoint(self.path, {
            "model": self.source_model.state_dict(),
            "config": self.config.__dict__,
            "tokenizer": self.tokenizer,
            "training": {"step": 25, "optimizer": "AdamW"},
        })

    def tearDown(self):
        self.temp.cleanup()

    def test_initialization_loads_weights_but_not_optimizer_state(self):
        target = OdinModel(self.config)
        initialize_model_weights(
            target, self.path, "cpu", self.config, self.tokenizer
        )
        for name, value in self.source_model.state_dict().items():
            self.assertTrue(torch.equal(target.state_dict()[name], value))

    def test_initialization_rejects_different_model_config(self):
        target = OdinModel(self.config)
        different = ModelConfig(
            vocab_size=256, context_length=16, d_model=16,
            n_heads=4, n_layers=1, dropout=0.0,
        )
        with self.assertRaisesRegex(ValueError, "configuration differs"):
            initialize_model_weights(
                target, self.path, "cpu", different, self.tokenizer
            )

    def test_initialization_rejects_different_tokenizer(self):
        target = OdinModel(self.config)
        with self.assertRaisesRegex(ValueError, "tokenizer differs"):
            initialize_model_weights(
                target, self.path, "cpu", self.config,
                {"type": "different", "vocab_size": 256},
            )


if __name__ == "__main__":
    unittest.main()
