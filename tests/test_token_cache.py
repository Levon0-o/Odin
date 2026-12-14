import json
import tempfile
import unittest
from pathlib import Path

import torch

from odin.token_cache import build_token_cache, load_token_cache
from odin.tokenizer import ByteBPETokenizer, ByteTokenizer


class StreamingTokenCacheTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source.txt"
        self.sample = (
            "ODIN token-cache boundary test: emoji 🚀, Polish zażółć gęślą jaźń, "
            "and mixed punctuation! " * 80
        )
        self.source.write_bytes(self.sample.encode("utf-8"))
        self.tokenizer = ByteBPETokenizer.train(
            self.sample,
            vocab_size=320,
            min_frequency=2,
        )

    def test_chunked_encoding_matches_whole_file_for_varied_boundaries(self):
        expected = self.tokenizer.encode(self.sample)
        for chunk_bytes in (1, 2, 7, 31, 128, 1024):
            with self.subTest(chunk_bytes=chunk_bytes):
                cache = self.root / f"tokens-{chunk_bytes}.i32"
                metadata = build_token_cache(
                    self.source,
                    self.tokenizer,
                    cache,
                    chunk_bytes=chunk_bytes,
                )
                tokens, cache_info = load_token_cache(
                    cache, self.source, self.tokenizer
                )
                self.assertEqual(tokens.dtype, torch.int32)
                self.assertEqual(tokens.tolist(), expected)
                self.assertEqual(metadata["token_count"], len(expected))
                self.assertEqual(cache_info["token_cache_storage_mode"], "memory_mapped_int32")
                self.assertEqual(cache_info["token_cache_sha256"], metadata["cache_sha256"])

    def test_chunked_encoder_accepts_chunks_inside_utf8_codepoints(self):
        raw = self.sample.encode("utf-8")
        cache = self.root / "tiny-chunks.i32"
        build_token_cache(self.source, self.tokenizer, cache, chunk_bytes=1)
        tokens, _ = load_token_cache(cache, self.source, self.tokenizer)
        self.assertEqual(self.tokenizer.decode(tokens.tolist()), raw.decode("utf-8"))

    def test_source_mutation_invalidates_cache(self):
        cache = self.root / "source.i32"
        build_token_cache(self.source, self.tokenizer, cache, chunk_bytes=23)
        self.source.write_bytes(self.source.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "Source text byte count|Source text does not match"):
            load_token_cache(cache, self.source, self.tokenizer)

    def test_tokenizer_mismatch_invalidates_cache(self):
        cache = self.root / "source.i32"
        build_token_cache(self.source, self.tokenizer, cache, chunk_bytes=23)
        other = ByteBPETokenizer.train("completely different vocabulary material " * 40, vocab_size=320)
        with self.assertRaisesRegex(ValueError, "Tokenizer vocabulary size|Tokenizer does not match"):
            load_token_cache(cache, self.source, other)

    def test_cache_tampering_is_detected(self):
        cache = self.root / "source.i32"
        build_token_cache(self.source, self.tokenizer, cache, chunk_bytes=23)
        corrupted = bytearray(cache.read_bytes())
        corrupted[0] ^= 0xFF
        cache.write_bytes(corrupted)
        with self.assertRaisesRegex(ValueError, "Token-cache file size|SHA-256"):
            load_token_cache(cache, self.source, self.tokenizer)

    def test_manifest_tampering_is_detected(self):
        cache = self.root / "source.i32"
        build_token_cache(self.source, self.tokenizer, cache, chunk_bytes=23)
        manifest = cache.with_suffix(cache.suffix + ".manifest.json")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        data["tokenizer_sha256"] = "0" * 64
        manifest.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Tokenizer does not match"):
            load_token_cache(cache, self.source, self.tokenizer)

    def test_non_bpe_tokenizers_are_rejected(self):
        with self.assertRaises(TypeError):
            build_token_cache(self.source, ByteTokenizer(), self.root / "byte.i32")
        with self.assertRaises(TypeError):
            load_token_cache(self.root / "missing.i32", self.source, ByteTokenizer())

    def test_invalid_chunk_size_is_rejected(self):
        for chunk_bytes in (0, -1, True, 1.5):
            with self.subTest(chunk_bytes=chunk_bytes):
                with self.assertRaises(ValueError):
                    build_token_cache(
                        self.source,
                        self.tokenizer,
                        self.root / f"bad-{chunk_bytes}.i32",
                        chunk_bytes=chunk_bytes,
                    )

    def test_empty_source_is_rejected(self):
        empty = self.root / "empty.txt"
        empty.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "empty source"):
            build_token_cache(empty, self.tokenizer, self.root / "empty.i32")

    def test_missing_manifest_is_rejected(self):
        cache = self.root / "source.i32"
        build_token_cache(self.source, self.tokenizer, cache, chunk_bytes=23)
        cache.with_suffix(cache.suffix + ".manifest.json").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "manifest"):
            load_token_cache(cache, self.source, self.tokenizer)


if __name__ == "__main__":
    unittest.main()
