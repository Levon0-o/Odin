import tempfile
import unittest
from pathlib import Path

from odin.research_memory import ResearchMemory


class ResearchMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.db = Path(self.temp.name) / "research.sqlite3"
        self.memory = ResearchMemory(self.db)

    def tearDown(self):
        self.memory.close()
        self.temp.cleanup()

    def add_source(self, url, *, lineage="publisher-a", allowed=False):
        return self.memory.add_source(
            url=url,
            title="A source title",
            publisher="Example Publisher",
            lineage_key=lineage,
            license_name="unknown",
            training_use_allowed=allowed,
        )

    def test_source_and_claim_evidence_round_trip(self):
        source = self.add_source("https://example.org/report")
        claim = self.memory.add_claim("A testable factual claim.", topic="science")
        self.memory.link_evidence(
            claim, source, stance="supports",
            excerpt="A short supporting passage.", locator="section 2",
        )
        stored = self.memory.get_claim(claim)
        self.assertEqual(stored["claim"], "A testable factual claim.")
        self.assertEqual(stored["verification_state"], "unverified")
        self.assertEqual(stored["evidence"][0]["source_id"], source)
        self.assertEqual(stored["evidence"][0]["stance"], "supports")

    def test_lineage_count_deduplicates_copied_sources(self):
        first = self.add_source("https://example.org/a", lineage="same-origin")
        second = self.add_source("https://mirror.example.net/a", lineage="same-origin")
        claim = self.memory.add_claim("Shared claim", topic="test")
        self.memory.link_evidence(claim, first, stance="supports")
        self.memory.link_evidence(claim, second, stance="supports")
        result = self.memory.search_claims("Shared claim")[0]
        self.assertEqual(result["source_count"], 2)
        self.assertEqual(result["supporting_lineages"], 1)

    def test_contradicting_evidence_is_counted_separately(self):
        supporting = self.add_source("https://example.org/support", lineage="origin-a")
        opposing = self.add_source("https://example.net/oppose", lineage="origin-b")
        claim = self.memory.add_claim("A disputed claim")
        self.memory.link_evidence(claim, supporting, stance="supports")
        self.memory.link_evidence(claim, opposing, stance="contradicts")
        result = self.memory.search_claims("disputed")[0]
        self.assertEqual(result["supporting_lineages"], 1)
        self.assertEqual(result["contradicting_lineages"], 1)

    def test_training_permission_defaults_to_false(self):
        source = self.add_source("https://example.org/no-training")
        stored = self.memory.get_claim(
            self.memory.add_claim("Permission check")
        )
        self.memory.link_evidence(stored["claim_id"], source, stance="mentions")
        evidence = self.memory.get_claim(stored["claim_id"])["evidence"][0]
        self.assertEqual(evidence["training_use_allowed"], 0)

    def test_rejects_non_http_urls_and_embedded_credentials(self):
        for url in ("file:///etc/passwd", "https://user:pass@example.org/"):
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    self.add_source(url)

    def test_rejects_invalid_evidence_stance(self):
        source = self.add_source("https://example.org/source")
        claim = self.memory.add_claim("Claim")
        with self.assertRaises(ValueError):
            self.memory.link_evidence(claim, source, stance="proves")

    def test_review_due_claims_are_marked_expired(self):
        source = self.add_source("https://example.org/review")
        claim = self.memory.add_claim("Time-sensitive claim", review_days=1)
        self.memory.link_evidence(claim, source, stance="supports")
        changed = self.memory.mark_review_due_expired(
            now="2999-01-01T00:00:00+00:00"
        )
        self.assertEqual(changed, 1)
        self.assertEqual(
            self.memory.get_claim(claim)["verification_state"], "expired"
        )
        self.assertEqual(self.memory.search_claims("Time-sensitive"), [])

    def test_source_upsert_is_stable_for_same_content(self):
        first = self.add_source("https://example.org/stable")
        second = self.add_source("https://example.org/stable")
        self.assertEqual(first, second)

    def test_training_permission_must_be_boolean(self):
        with self.assertRaises(ValueError):
            self.memory.add_source(
                url="https://example.org/bad",
                title="Bad declaration",
                training_use_allowed="yes",
            )


if __name__ == "__main__":
    unittest.main()
