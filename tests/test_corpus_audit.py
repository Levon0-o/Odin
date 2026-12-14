import json
import tempfile
import unittest
from pathlib import Path

from odin.corpus import build_corpus
from odin.corpus_audit import audit_corpus


class CorpusAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.sources = self.root / "raw"
        self.sources.mkdir()
        self.corpus = self.root / "corpus.txt"
        self.source_manifest = self.root / "sources.json"
        self.source_manifest.write_text(json.dumps({
            "sources": [
                {
                    "path": "alpha.txt",
                    "title": "Alpha",
                    "source": "local fixture",
                    "license": "CC0-1.0",
                    "use_allowed": True,
                },
                {
                    "path": "beta.txt",
                    "title": "Beta",
                    "source": "local fixture",
                    "license": "CC0-1.0",
                    "use_allowed": True,
                },
                {
                    "path": "alpha-copy.txt",
                    "title": "Alpha copy",
                    "source": "local fixture",
                    "license": "CC0-1.0",
                    "use_allowed": True,
                },
            ]
        }), encoding="utf-8")
        self.alpha = (
            "Alpha is a distinct training document. It contains enough ordinary "
            "text to support a corpus integrity check. " * 5
        )
        self.beta = (
            "Beta discusses a separate subject with different wording and facts. "
            "The content is deliberately distinct from the alpha document. " * 5
        )
        (self.sources / "alpha.txt").write_text(self.alpha, encoding="utf-8")
        (self.sources / "beta.txt").write_text(self.beta, encoding="utf-8")
        (self.sources / "alpha-copy.txt").write_text(self.alpha, encoding="utf-8")
        self.metadata = build_corpus(self.sources, self.source_manifest, self.corpus)
        self.sidecar = self.corpus.with_suffix(".txt.manifest.json")

    def test_valid_corpus_passes_and_checks_original_source_manifest(self):
        report = audit_corpus(
            self.corpus,
            self.sources,
            source_manifest=self.source_manifest,
            min_document_characters=1,
        )
        self.assertEqual(report["status"], "passed")
        self.assertEqual(report["summary"]["unique_documents"], 2)
        self.assertEqual(report["summary"]["duplicate_documents"], 1)
        self.assertEqual(report["summary"]["errors"], 0)
        self.assertEqual(report["source_manifest_sha256"], self.metadata["source_manifest_sha256"])

    def test_source_change_is_detected(self):
        (self.sources / "alpha.txt").write_text(self.alpha + " changed", encoding="utf-8")
        report = audit_corpus(self.corpus, self.sources, min_document_characters=1)
        codes = {item["code"] for item in report["errors"]}
        self.assertEqual(report["status"], "failed")
        self.assertIn("source_hash_mismatch", codes)
        self.assertIn("corpus_reconstruction_mismatch", codes)

    def test_corpus_tampering_is_detected(self):
        self.corpus.write_text("tampered corpus\n", encoding="utf-8")
        report = audit_corpus(self.corpus, self.sources, min_document_characters=1)
        codes = {item["code"] for item in report["errors"]}
        self.assertIn("corpus_hash_mismatch", codes)
        self.assertIn("corpus_reconstruction_mismatch", codes)

    def test_path_traversal_in_sidecar_is_rejected(self):
        outside = self.root / "outside.txt"
        outside.write_text("outside source", encoding="utf-8")
        sidecar = json.loads(self.sidecar.read_text(encoding="utf-8"))
        sidecar["documents"][0]["path"] = "../outside.txt"
        self.sidecar.write_text(json.dumps(sidecar), encoding="utf-8")
        report = audit_corpus(self.corpus, self.sources, min_document_characters=1)
        self.assertEqual(report["status"], "failed")
        self.assertIn("source_unreadable", {item["code"] for item in report["errors"]})

    def test_modified_original_manifest_is_detected(self):
        self.source_manifest.write_text(self.source_manifest.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        report = audit_corpus(
            self.corpus,
            self.sources,
            source_manifest=self.source_manifest,
            min_document_characters=1,
        )
        self.assertIn(
            "source_manifest_hash_mismatch",
            {item["code"] for item in report["errors"]},
        )

    def test_quality_heuristics_warn_without_claiming_integrity_failure(self):
        short = self.sources / "short.txt"
        short.write_text("repeat\n" * 7, encoding="utf-8")
        manifest = self.root / "short-sources.json"
        manifest.write_text(json.dumps({
            "sources": [{
                "path": "short.txt",
                "title": "Short",
                "source": "local fixture",
                "license": "CC0-1.0",
                "use_allowed": True,
            }]
        }), encoding="utf-8")
        corpus = self.root / "short-corpus.txt"
        build_corpus(self.sources, manifest, corpus)
        report = audit_corpus(
            corpus,
            self.sources,
            min_document_characters=100,
            max_repeated_line_fraction=0.5,
        )
        self.assertEqual(report["status"], "warning")
        self.assertEqual(report["summary"]["errors"], 0)
        warning_codes = {item["code"] for item in report["warnings"]}
        self.assertIn("short_document", warning_codes)
        self.assertIn("repeated_lines", warning_codes)

    def test_invalid_thresholds_are_rejected(self):
        with self.assertRaises(ValueError):
            audit_corpus(self.corpus, self.sources, min_document_characters=-1)
        with self.assertRaises(ValueError):
            audit_corpus(self.corpus, self.sources, max_repeated_line_fraction=1.1)

    def test_malformed_sidecar_is_rejected(self):
        self.sidecar.write_text("{broken", encoding="utf-8")
        with self.assertRaises(ValueError):
            audit_corpus(self.corpus, self.sources)


if __name__ == "__main__":
    unittest.main()
