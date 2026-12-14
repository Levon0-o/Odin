import unittest
from unittest.mock import patch

from odin.research_search import (
    SearchResult,
    discover_sources,
    normalize_result_url,
)


class FakeProvider:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, *, limit=10):
        self.calls.append((query, limit))
        return self.results


class ResearchSearchTests(unittest.TestCase):
    @patch("odin.research_search._validate_public_url", side_effect=lambda url: url)
    def test_discovers_and_deduplicates_urls(self, _validate):
        provider = FakeProvider([
            SearchResult("https://Example.org/story?utm_source=feed", "First"),
            SearchResult("https://example.org/story#section", "Duplicate"),
            SearchResult("https://another.example/report", "Second"),
        ])
        results = discover_sources("dinosaurs and birds", provider, limit=5)
        self.assertEqual(
            [item.url for item in results],
            ["https://example.org/story", "https://another.example/report"],
        )
        self.assertEqual(provider.calls, [("dinosaurs and birds", 5)])

    @patch("odin.research_search._validate_public_url", side_effect=lambda url: url)
    def test_preserves_provider_metadata_and_order(self, _validate):
        provider = FakeProvider([
            SearchResult("https://example.org/a", "A", "Snippet A", "provider-x", 4),
            SearchResult("https://example.org/b", "B", "Snippet B", "provider-x", 5),
        ])
        results = discover_sources("question", provider, limit=2)
        self.assertEqual(results[0].title, "A")
        self.assertEqual(results[0].snippet, "Snippet A")
        self.assertEqual(results[0].provider, "provider-x")
        self.assertEqual(results[0].rank, 4)

    @patch("odin.research_search._validate_public_url", side_effect=lambda url: url)
    def test_stops_at_requested_limit(self, _validate):
        provider = FakeProvider([
            SearchResult(f"https://example.org/{index}") for index in range(5)
        ])
        self.assertEqual(len(discover_sources("q", provider, limit=2)), 2)

    def test_rejects_invalid_query_and_limit(self):
        provider = FakeProvider([])
        for query in ("", "  ", None):
            with self.subTest(query=query), self.assertRaises(ValueError):
                discover_sources(query, provider)
        for limit in (0, 101, True, 1.5):
            with self.subTest(limit=limit), self.assertRaises(ValueError):
                discover_sources("question", provider, limit=limit)

    def test_rejects_invalid_provider_and_results(self):
        with self.assertRaises(TypeError):
            discover_sources("question", object())
        with self.assertRaises(TypeError):
            discover_sources("question", FakeProvider(["https://example.org"]))

    @patch("odin.research_search._validate_public_url", side_effect=lambda url: url)
    def test_normalizes_tracking_parameters(self, _validate):
        self.assertEqual(
            normalize_result_url(
                "HTTPS://Example.org:443/path?keep=yes&utm_campaign=x&fbclid=abc#top"
            ),
            "https://example.org/path?keep=yes",
        )


if __name__ == "__main__":
    unittest.main()
