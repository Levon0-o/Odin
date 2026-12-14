import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import parse_qs, urlparse

from odin.wikipedia_corpus import (
    LICENSE,
    LICENSE_URL,
    _slug,
    approve_manifest,
    fetch_pages,
    prepare_corpus,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def read(self):
        return self.payload


def api_payload():
    return {
        "query": {
            "pages": [
                {
                    "pageid": 42,
                    "lastrevid": 987,
                    "title": "Artificial intelligence",
                    "fullurl": "https://en.wikipedia.org/wiki/Artificial_intelligence",
                    "extract": "A useful encyclopedic article. " * 40,
                },
                {
                    "pageid": 43,
                    "title": "Missing article",
                    "missing": True,
                    "extract": "",
                },
                {
                    "pageid": 44,
                    "title": "Short article",
                    "extract": "Too short.",
                },
            ]
        }
    }


class WikipediaCorpusTests(unittest.TestCase):
    def test_fetch_pages_uses_mediawiki_api_and_skips_missing_or_short_pages(self):
        requests = []

        def opener(request, timeout):
            requests.append(request)
            self.assertEqual(timeout, 45)
            return FakeResponse(api_payload())

        pages = fetch_pages(
            ["Artificial intelligence"],
            request_delay=0,
            opener=opener,
        )

        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["page_id"], 42)
        self.assertEqual(pages[0]["revision_id"], 987)
        self.assertEqual(pages[0]["title"], "Artificial intelligence")
        self.assertIn("Artificial_intelligence", pages[0]["url"])
        self.assertEqual(
            parse_qs(urlparse(requests[0].full_url).query)["action"],
            ["query"],
        )
        params = parse_qs(urlparse(requests[0].full_url).query)
        self.assertEqual(params["exlimit"], ["1"])
        self.assertEqual(params["titles"], ["Artificial intelligence"])
        self.assertIn("ODIN-TrainingCorpus", requests[0].get_header("User-agent"))

    def test_fetch_pages_uses_single_title_requests_and_respects_request_delay(self):
        requests = []
        waits = []

        def opener(request, timeout):
            requests.append(request)
            return FakeResponse({"query": {"pages": []}})

        pages = fetch_pages(
            [f"Article {index}" for index in range(21)],
            request_delay=0.25,
            opener=opener,
            sleep=waits.append,
        )

        self.assertEqual(pages, [])
        self.assertEqual(len(requests), 21)
        self.assertEqual(waits, [0.25] * 20)
        self.assertTrue(all(len(parse_qs(urlparse(request.full_url).query)["titles"]) == 1 for request in requests))

    def test_prepare_corpus_writes_source_files_and_unapproved_manifest_by_default(self):
        page = {
            "page_id": 42,
            "revision_id": 987,
            "title": "Artificial intelligence",
            "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
            "extract": "A useful encyclopedic article. " * 40,
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "raw"
            manifest_path = Path(temporary) / "sources.json"
            with patch("odin.wikipedia_corpus.fetch_pages", return_value=[page]):
                report = prepare_corpus(
                    output_root=root,
                    manifest_path=manifest_path,
                    max_articles=1,
                )

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(report["article_count"], 1)
            self.assertFalse(report["use_allowed"])
            self.assertEqual(manifest["license"], LICENSE)
            self.assertEqual(manifest["license_url"], LICENSE_URL)
            self.assertFalse(manifest["sources"][0]["use_allowed"])
            self.assertTrue((root / manifest["sources"][0]["path"]).is_file())
            attribution = (root / "ATTRIBUTION.md").read_text(encoding="utf-8")
            self.assertIn("Artificial intelligence", attribution)
            self.assertIn("revision history", attribution)

    def test_prepare_corpus_marks_sources_approved_only_after_explicit_acceptance(self):
        page = {
            "page_id": 42,
            "revision_id": 987,
            "title": "Artificial intelligence",
            "url": "https://en.wikipedia.org/wiki/Artificial_intelligence",
            "extract": "A useful encyclopedic article. " * 40,
        }

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "raw"
            manifest_path = Path(temporary) / "sources.json"
            with patch("odin.wikipedia_corpus.fetch_pages", return_value=[page]):
                prepare_corpus(
                    output_root=root,
                    manifest_path=manifest_path,
                    max_articles=1,
                    accept_license=True,
                )
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertTrue(manifest["sources"][0]["use_allowed"])

    def test_approve_manifest_marks_sources_after_explicit_review(self):
        payload = {
            "license": LICENSE,
            "sources": [
                {
                    "path": "article.txt",
                    "title": "Artificial intelligence",
                    "source": "https://en.wikipedia.org/wiki/Artificial_intelligence",
                    "license": LICENSE,
                    "use_allowed": False,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "sources.json"
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            approved = approve_manifest(manifest_path)
            result = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(approved, 1)
            self.assertTrue(result["sources"][0]["use_allowed"])
            self.assertEqual(result["approval"]["license"], LICENSE)

    def test_approve_manifest_rejects_unexpected_licenses(self):
        payload = {
            "license": "unknown",
            "sources": [],
        }
        with tempfile.TemporaryDirectory() as temporary:
            manifest_path = Path(temporary) / "sources.json"
            manifest_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                approve_manifest(manifest_path)

    def test_prepare_corpus_refuses_to_overwrite_existing_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "raw"
            root.mkdir()
            (root / "keep.txt").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                prepare_corpus(
                    output_root=root,
                    manifest_path=Path(temporary) / "sources.json",
                    max_articles=1,
                )
            self.assertEqual((root / "keep.txt").read_text(encoding="utf-8"), "keep")

    def test_invalid_article_count_is_rejected(self):
        with self.assertRaises(ValueError):
            prepare_corpus(max_articles=0)
        with self.assertRaises(ValueError):
            prepare_corpus(max_articles=10000)

    def test_slug_is_safe_and_bounded(self):
        self.assertEqual(_slug("Artificial intelligence"), "artificial-intelligence")
        self.assertLessEqual(len(_slug("A" * 500)), 72)
        self.assertEqual(_slug(" !!! "), "article")


if __name__ == "__main__":
    unittest.main()
