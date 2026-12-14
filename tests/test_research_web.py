import unittest
from unittest.mock import MagicMock, patch

from odin.research_web import (
    PageFetchError,
    _validate_public_url,
    extract_page,
    inspect_page,
)


class ResearchWebTests(unittest.TestCase):
    def test_extracts_page_text_and_metadata(self):
        html = """
        <html><head>
          <title>Field Report</title>
          <meta name="description" content="A useful summary">
          <meta name="author" content="Researcher">
          <meta property="article:published_time" content="2026-01-02">
          <link rel="canonical" href="/canonical">
        </head><body>
          <h1>Evidence</h1><p>Birds are living dinosaurs.</p>
          <script>ignoreThisSecret()</script>
          <style>.hidden { display:none }</style>
          <a href="/reference">Reference</a>
        </body></html>
        """
        page = extract_page(html, "https://example.org/article")
        self.assertEqual(page["title"], "Field Report")
        self.assertEqual(page["canonical_url"], "https://example.org/canonical")
        self.assertEqual(page["author"], "Researcher")
        self.assertIn("Birds are living dinosaurs.", page["text"])
        self.assertNotIn("ignoreThisSecret", page["text"])
        self.assertEqual(page["links"], ["https://example.org/reference"])
        self.assertEqual(len(page["content_sha256"]), 64)

    def test_blocks_local_and_non_http_destinations(self):
        for url in (
            "file:///etc/passwd",
            "http://127.0.0.1/",
            "http://localhost/",
            "https://user:pass@example.org/",
        ):
            with self.subTest(url=url):
                with self.assertRaises((ValueError, PageFetchError)):
                    _validate_public_url(url)

    def test_rejects_bad_limits(self):
        with self.assertRaises(ValueError):
            inspect_page("https://example.org", max_bytes=0)
        with self.assertRaises(ValueError):
            inspect_page("https://example.org", timeout=0)

    @patch("odin.research_web.urllib.request.build_opener")
    @patch("odin.research_web._validate_public_url", side_effect=lambda url: url)
    def test_inspects_html_response(self, _validate, build_opener):
        response = MagicMock()
        response.geturl.return_value = "https://example.org/page"
        response.headers.get_content_type.return_value = "text/html"
        response.headers.get_content_charset.return_value = "utf-8"
        response.read.return_value = b"<html><title>Test</title><p>Actual page text</p></html>"
        response.__enter__.return_value = response
        build_opener.return_value.open.return_value = response

        page = inspect_page("https://example.org/page")
        self.assertEqual(page["title"], "Test")
        self.assertIn("Actual page text", page["text"])

    @patch("odin.research_web.urllib.request.build_opener")
    @patch("odin.research_web._validate_public_url", side_effect=lambda url: url)
    def test_rejects_unsupported_content_type(self, _validate, build_opener):
        response = MagicMock()
        response.geturl.return_value = "https://example.org/file"
        response.headers.get_content_type.return_value = "application/octet-stream"
        response.__enter__.return_value = response
        build_opener.return_value.open.return_value = response

        with self.assertRaises(PageFetchError):
            inspect_page("https://example.org/file")


if __name__ == "__main__":
    unittest.main()
