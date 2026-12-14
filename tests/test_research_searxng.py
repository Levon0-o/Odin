import json
import unittest
from unittest.mock import MagicMock, patch

from odin.research_searxng import SearXNGError, SearXNGProvider


class SearXNGTests(unittest.TestCase):
    @patch("odin.research_searxng._validate_public_url", side_effect=lambda url: url)
    @patch("odin.research_searxng.urllib.request.build_opener")
    def test_parses_json_results(self, build_opener, _validate):
        response = MagicMock()
        response.read.return_value = json.dumps({
            "results": [
                {
                    "url": "https://example.org/article",
                    "title": "Article",
                    "content": "Discovery snippet",
                    "engines": ["engine-a", "engine-b"],
                },
                {"url": "https://example.net/report", "title": "Report"},
            ]
        }).encode()
        response.__enter__.return_value = response
        build_opener.return_value.open.return_value = response

        provider = SearXNGProvider("https://search.example")
        results = provider.search("research question", limit=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].url, "https://example.org/article")
        self.assertEqual(results[0].title, "Article")
        self.assertEqual(results[0].snippet, "Discovery snippet")
        self.assertEqual(results[0].provider, "engine-a, engine-b")
        request = build_opener.return_value.open.call_args.args[0]
        self.assertIn("format=json", request.full_url)
        self.assertIn("research+question", request.full_url)

    @patch("odin.research_searxng._validate_public_url", side_effect=lambda url: url)
    @patch("odin.research_searxng.urllib.request.build_opener")
    def test_skips_malformed_result_items(self, build_opener, _validate):
        response = MagicMock()
        response.read.return_value = b'{"results":[null, {}, {"url":"https://example.org"}]}'
        response.__enter__.return_value = response
        build_opener.return_value.open.return_value = response
        results = SearXNGProvider("https://search.example").search("q")
        self.assertEqual([item.url for item in results], ["https://example.org"])

    @patch("odin.research_searxng._validate_public_url", side_effect=lambda url: url)
    @patch("odin.research_searxng.urllib.request.build_opener")
    def test_rejects_invalid_json(self, build_opener, _validate):
        response = MagicMock()
        response.read.return_value = b"not-json"
        response.__enter__.return_value = response
        build_opener.return_value.open.return_value = response
        with self.assertRaises(SearXNGError):
            SearXNGProvider("https://search.example").search("q")

    @patch("odin.research_searxng._validate_public_url", side_effect=lambda url: url)
    def test_rejects_query_in_base_url(self, _validate):
        with self.assertRaises(ValueError):
            SearXNGProvider("https://search.example/?token=x")

    @patch("odin.research_searxng._validate_public_url", side_effect=lambda url: url)
    @patch("odin.research_searxng.urllib.request.build_opener")
    def test_rejects_oversized_response(self, build_opener, _validate):
        response = MagicMock()
        response.read.return_value = b"x" * (2 * 1024 * 1024 + 1)
        response.__enter__.return_value = response
        build_opener.return_value.open.return_value = response
        with self.assertRaises(SearXNGError):
            SearXNGProvider("https://search.example").search("q")


if __name__ == "__main__":
    unittest.main()
