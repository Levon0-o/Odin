import json
import tempfile
import unittest
from pathlib import Path

import torch

from odin.corpus import build_corpus
from odin.sharded_data import ShardedTokenDataset, load_sharded_token_splits
from odin.shards import build_token_shards
from odin.tokenizer import ByteBPETokenizer, ByteTokenizer


class ShardedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = self.root / "raw"
        self.sources.mkdir()
        self.source_manifest = self.root / "sources.json"
        source_records = []
        for index in range(5):
            text = (
                f"Document {index} introduces a distinct topic and a stable source boundary. "
                f"ODIN corpus streaming fixture section {index}. "
            ) * 45
            (self.sources / f"document-{index}.txt").write_text(text, encoding="utf-8")
            source_records.append({
                "path": f"document-{index}.txt",
                "title": f"Document {index}",
                "source": "synthetic fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
            })
        self.source_manifest.write_text(
            json.dumps({"sources": source_records}, indent=2),
            encoding="utf-8",
        )
        self.corpus = self.root / "corpus.txt"
        build_corpus(self.sources, self.source_manifest, self.corpus)
        self.provenance = self.corpus.with_suffix(".txt.manifest.json")
        self.tokenizer = ByteTokenizer()
        self.tokenizer_path = self.root / "tokenizer.json"
        self.tokenizer_path.write_text(
            json.dumps(self.tokenizer.to_dict()),
            encoding="utf-8",
        )

    def build(self, output_name="shards"):
        output = self.root / output_name
        manifest = build_token_shards(
            self.provenance,
            self.sources,
            self.tokenizer_path,
            output,
            validation_fraction=0.2,
            max_shard_tokens=256,
            context_length=32,
        )
        return output, manifest

    def test_build_and_load_memory_mapped_train_and_validation_shards(self):
        output, manifest = self.build()
        train, validation, info = load_sharded_token_splits(
            output / "manifest.json", self.tokenizer, context_length=32
        )
        self.assertEqual(info["storage_mode"], "memory_mapped_shards")
        self.assertGreaterEqual(train.token_count, 33)
        self.assertGreaterEqual(validation.token_count, 33)
        self.assertEqual(train.token_count, manifest["summary"]["train_tokens"])
        self.assertEqual(validation.token_count, manifest["summary"]["validation_tokens"])
        self.assertEqual(
            set(manifest["train_documents"]).intersection(manifest["validation_documents"]),
            set(),
        )
        self.assertEqual(manifest["split_policy"], "final_documents_by_manifest_order")
        self.assertGreater(info["train_shards"], 1)

        torch.manual_seed(77)
        x, y = train.get_batch(batch_size=8, context_length=32, device="cpu")
        self.assertEqual(tuple(x.shape), (8, 32))
        self.assertEqual(tuple(y.shape), (8, 32))
        self.assertTrue(torch.equal(y[:, :-1], x[:, 1:]))
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)

    def test_shard_windows_never_cross_file_boundaries(self):
        dataset = ShardedTokenDataset(
            [
                torch.full((12,), 11, dtype=torch.uint8),
                torch.full((12,), 29, dtype=torch.uint8),
            ],
            context_length=5,
        )
        torch.manual_seed(3)
        x, y = dataset.get_batch(batch_size=64, context_length=5, device="cpu")
        self.assertTrue(torch.all(x == x[:, :1]))
        self.assertTrue(torch.all(y == y[:, :1]))
        self.assertTrue(torch.equal(x, y))

    def test_shard_files_are_hash_verified(self):
        output, manifest = self.build()
        first_shard = output / manifest["shards"][0]["path"]
        with first_shard.open("ab") as stream:
            stream.write(b"tamper")
        with self.assertRaisesRegex(ValueError, "byte size|SHA-256"):
            load_sharded_token_splits(output / "manifest.json", self.tokenizer, 32)

    def test_tokenizer_fingerprint_must_match_manifest(self):
        output, _ = self.build()
        different = ByteBPETokenizer.train("different tokenizer vocabulary " * 20, vocab_size=280)
        with self.assertRaisesRegex(ValueError, "different tokenizer"):
            load_sharded_token_splits(output / "manifest.json", different, 32)

    def test_path_escape_in_shard_manifest_is_rejected(self):
        output, manifest = self.build()
        path = output / "manifest.json"
        manifest_data = json.loads(path.read_text(encoding="utf-8"))
        manifest_data["shards"][0]["path"] = "../outside.tok"
        path.write_text(json.dumps(manifest_data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "escapes the manifest directory"):
            load_sharded_token_splits(path, self.tokenizer, 32)

    def test_deterministic_shard_bytes_for_same_sources(self):
        _, first = self.build("first")
        _, second = self.build("second")
        self.assertEqual(
            [(item["split"], item["token_count"], item["sha256"]) for item in first["shards"]],
            [(item["split"], item["token_count"], item["sha256"]) for item in second["shards"]],
        )
        self.assertEqual(first["train_documents"], second["train_documents"])
        self.assertEqual(first["validation_documents"], second["validation_documents"])

    def test_builder_requires_multiple_source_documents(self):
        one_root = self.root / "one-raw"
        one_root.mkdir()
        one_file = one_root / "one.txt"
        one_file.write_text("one source document " * 100, encoding="utf-8")
        one_manifest = self.root / "one-sources.json"
        one_manifest.write_text(json.dumps({
            "sources": [{
                "path": "one.txt",
                "title": "One",
                "source": "fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
            }]
        }), encoding="utf-8")
        one_corpus = self.root / "one-corpus.txt"
        build_corpus(one_root, one_manifest, one_corpus)
        with self.assertRaisesRegex(ValueError, "at least two unique source documents"):
            build_token_shards(
                one_corpus.with_suffix(".txt.manifest.json"),
                one_root,
                self.tokenizer_path,
                self.root / "one-shards",
                context_length=32,
            )

    def test_invalid_shard_size_and_validation_fraction_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_shard_tokens"):
            build_token_shards(
                self.provenance, self.sources, self.tokenizer_path,
                self.root / "bad-shard-size", max_shard_tokens=32, context_length=32,
            )
        with self.assertRaisesRegex(ValueError, "validation_fraction"):
            build_token_shards(
                self.provenance, self.sources, self.tokenizer_path,
                self.root / "bad-validation", validation_fraction=1.0,
                max_shard_tokens=256, context_length=32,
            )

    def test_source_change_after_corpus_build_is_rejected(self):
        source = self.sources / "document-0.txt"
        source.write_text(source.read_text(encoding="utf-8") + "changed", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed since corpus build"):
            self.build("changed-source")


if __name__ == "__main__":
    unittest.main()
