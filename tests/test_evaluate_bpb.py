import hashlib
import json
import math
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

from odin.checkpoint import save_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.evaluate_bpb import (
    evaluate_checkpoint,
    evaluate_token_stream,
    load_evaluation_documents,
)
from odin.tokenizer import ByteTokenizer


class ConstantLossModel:
    def __init__(self, loss=math.log(2.0)):
        self.loss = float(loss)
        self.windows = []

    def eval(self):
        return self

    def __call__(self, inputs, targets):
        self.windows.append((inputs.detach().cpu().clone(), targets.detach().cpu().clone()))
        return None, torch.tensor(self.loss, device=inputs.device)


class EvaluateTokenStreamTests(unittest.TestCase):
    def test_token_context_counts_each_prediction_once(self):
        model = ConstantLossModel()
        tokens = torch.arange(10)
        result = evaluate_token_stream(
            model,
            tokens,
            [1] * len(tokens),
            context_length=4,
            context_mode="tokens",
        )

        self.assertEqual(result["tokens"], 10)
        self.assertEqual(result["predictions"], 9)
        self.assertEqual(result["predicted_bytes"], 9)
        self.assertEqual(result["windows"], 3)
        self.assertEqual(result["maximum_input_tokens"], 4)
        self.assertAlmostEqual(result["bits_per_byte"], 5.0 / 9.0)
        self.assertEqual(
            [inputs.shape[1] for inputs, _ in model.windows],
            [4, 4, 1],
        )

    def test_byte_context_respects_raw_byte_budget_and_counts_all_targets(self):
        model = ConstantLossModel()
        tokens = torch.arange(6)
        byte_lengths = [1, 2, 3, 1, 2, 1]

        result = evaluate_token_stream(
            model,
            tokens,
            byte_lengths,
            context_length=10,
            context_mode="bytes",
            byte_context=4,
        )

        self.assertEqual(result["predictions"], 5)
        self.assertEqual(result["predicted_bytes"], sum(byte_lengths[1:]))
        self.assertEqual(result["windows"], 3)
        self.assertEqual(result["maximum_input_bytes"], 4)
        self.assertAlmostEqual(result["bits_per_byte"], 1.0)
        self.assertEqual(
            [inputs.shape[1] for inputs, _ in model.windows],
            [2, 2, 1],
        )

    def test_byte_context_also_respects_model_token_limit(self):
        model = ConstantLossModel()
        tokens = torch.arange(8)
        result = evaluate_token_stream(
            model,
            tokens,
            [1] * len(tokens),
            context_length=3,
            context_mode="bytes",
            byte_context=100,
        )
        self.assertEqual(result["maximum_input_tokens"], 3)
        self.assertEqual(result["predictions"], 7)

    def test_rejects_token_larger_than_byte_context(self):
        model = ConstantLossModel()
        with self.assertRaisesRegex(ValueError, "larger than byte_context"):
            evaluate_token_stream(
                model,
                torch.tensor([0, 1, 2]),
                [1, 5, 1],
                context_length=8,
                context_mode="bytes",
                byte_context=4,
            )

    def test_rejects_invalid_shapes_and_byte_lengths(self):
        model = ConstantLossModel()

        with self.assertRaises(ValueError):
            evaluate_token_stream(
                model, torch.ones((1, 4)), [1, 1, 1, 1],
                context_length=4,
            )

        with self.assertRaises(ValueError):
            evaluate_token_stream(
                model, torch.tensor([1]), [1],
                context_length=4,
            )

        with self.assertRaises(ValueError):
            evaluate_token_stream(
                model, torch.tensor([1, 2]), [1],
                context_length=4,
            )

        with self.assertRaises(ValueError):
            evaluate_token_stream(
                model, torch.tensor([1, 2]), [1, 0],
                context_length=4,
            )

    def test_rejects_invalid_context_settings_and_nonfinite_loss(self):
        with self.assertRaises(ValueError):
            evaluate_token_stream(
                ConstantLossModel(), torch.tensor([1, 2]), [1, 1],
                context_length=0,
            )

        with self.assertRaises(ValueError):
            evaluate_token_stream(
                ConstantLossModel(), torch.tensor([1, 2]), [1, 1],
                context_length=4, context_mode="unknown",
            )

        with self.assertRaises(ValueError):
            evaluate_token_stream(
                ConstantLossModel(float("nan")),
                torch.tensor([1, 2]), [1, 1],
                context_length=4,
            )


class EvaluationDocumentTests(unittest.TestCase):
    def test_manifest_load_verifies_hash_and_byte_count(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_root = root / "documents"
            data_root.mkdir()
            document = data_root / "one.txt"
            raw = "ODIN evaluation — test".encode("utf-8")
            document.write_bytes(raw)

            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "sources": [{
                        "path": "one.txt",
                        "title": "One",
                        "sha256": hashlib.sha256(raw).hexdigest(),
                        "bytes": len(raw),
                    }]
                }),
                encoding="utf-8",
            )

            documents, info = load_evaluation_documents(
                manifest_path=manifest,
                data_root=data_root,
            )

            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0]["title"], "One")
            self.assertEqual(documents[0]["raw_bytes"], len(raw))
            self.assertEqual(
                info["manifest_sha256"],
                hashlib.sha256(manifest.read_bytes()).hexdigest(),
            )

    def test_manifest_rejects_path_traversal(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_root = root / "documents"
            data_root.mkdir()
            (root / "outside.txt").write_text("outside", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps({"sources": [{"path": "../outside.txt"}]}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "escapes the data root"):
                load_evaluation_documents(
                    manifest_path=manifest,
                    data_root=data_root,
                )

    def test_manifest_rejects_hash_and_byte_count_mismatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data_root = root / "documents"
            data_root.mkdir()
            (data_root / "one.txt").write_text("valid text", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(
                json.dumps({
                    "sources": [{
                        "path": "one.txt",
                        "sha256": "0" * 64,
                        "bytes": 10,
                    }]
                }),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                load_evaluation_documents(
                    manifest_path=manifest,
                    data_root=data_root,
                )

            manifest.write_text(
                json.dumps({
                    "sources": [{
                        "path": "one.txt",
                        "bytes": 999,
                    }]
                }),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "byte count mismatch"):
                load_evaluation_documents(
                    manifest_path=manifest,
                    data_root=data_root,
                )

    def test_direct_data_files_are_supported(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.txt"
            path.write_text("ODIN independent evaluation", encoding="utf-8")
            documents, info = load_evaluation_documents(data_paths=[path])

            self.assertEqual(len(documents), 1)
            self.assertEqual(documents[0]["title"], "sample")
            self.assertIsNone(info["manifest_sha256"])

    def test_checkpoint_evaluation_returns_reproducible_bpb_fields(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = ModelConfig(
                vocab_size=256,
                context_length=4,
                d_model=8,
                n_heads=2,
                n_layers=1,
                dropout=0.0,
            )
            model = OdinModel(cfg)
            checkpoint = root / "model.pt"
            save_checkpoint(checkpoint, {
                "config": asdict(cfg),
                "model": model.state_dict(),
                "tokenizer": ByteTokenizer().to_dict(),
            })

            data = root / "document.txt"
            data.write_text("ODIN evaluation document.", encoding="utf-8")
            documents, _ = load_evaluation_documents(data_paths=[data])

            result = evaluate_checkpoint(
                checkpoint,
                documents,
                device="cpu",
                context_mode="tokens",
            )

            self.assertEqual(result["documents"], 1)
            self.assertEqual(result["predictions"], len(data.read_bytes()) - 1)
            self.assertEqual(result["predicted_bytes"], len(data.read_bytes()) - 1)
            self.assertTrue(math.isfinite(result["aggregate_bits_per_byte"]))
            self.assertEqual(len(result["checkpoint_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
