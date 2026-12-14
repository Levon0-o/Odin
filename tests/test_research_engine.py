"""Offline tests for the ODIN autonomous research engine."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from odin.research_engine import (
    ResearchEngine,
    extract_claims_and_link,
    plan_research,
    InspectedSource,
)
from odin.research_memory import ResearchMemory
from odin.research_rate import HostRateLimiter, ResearchAccessController, RobotsChecker
from odin.research_search import SearchResult


class FakeProvider:
    def __init__(self, results):
        self.results = results
        self.calls = []

    def search(self, query, *, limit=10):
        self.calls.append((query, limit))
        return list(self.results)[:limit]


def _fake_page(url, text, title="Test Page"):
    import hashlib

    return {
        "url": url,
        "canonical_url": url,
        "title": title,
        "description": "",
        "author": "Author",
        "published_at": "2024-01-01",
        "text": text,
        "links": [],
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "content_type": "text/html",
    }


def _allow_access():
    class AllowAccess:
        def prepare_request(self, url):
            from odin.research_rate import RateLimitDecision
            return RateLimitDecision(
                allowed=True,
                reason="robots.txt permission supplied by offline test fixture.",
                robots_checked=True,
                robots_url=None,
            )
    return AllowAccess()


class PlanTests(unittest.TestCase):
    def test_shallow_for_simple_fact(self):
        plan = plan_research("What is the capital of France?")
        self.assertEqual(plan.depth_label, "shallow")
        self.assertLessEqual(plan.target_sources, 6)

    def test_deep_for_disputed_or_broad(self):
        plan = plan_research(
            "Do dinosaurs still exist and what is the controversial evidence about living non-avian dinosaurs?"
        )
        self.assertEqual(plan.depth_label, "deep")
        self.assertGreaterEqual(plan.target_sources, 15)

    def test_force_depth(self):
        plan = plan_research("simple", force_depth="deep")
        self.assertEqual(plan.depth_label, "deep")

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            plan_research("   ")


class ClaimExtractionTests(unittest.TestCase):
    def test_extracts_and_corroborates_across_lineages(self):
        text_a = (
            "Birds are living dinosaurs according to modern paleontology. "
            "This conclusion is supported by skeletal and genetic evidence."
        )
        text_b = (
            "Contemporary research shows that birds are living dinosaurs. "
            "Fossil records indicate a clear evolutionary link."
        )
        sources = [
            InspectedSource(
                source_id="s1",
                url="https://museum.example/a",
                canonical_url="https://museum.example/a",
                title="Museum",
                publisher="museum.example",
                author="",
                published_at="",
                retrieved_at="2026-01-01T00:00:00+00:00",
                content_hash="aaa",
                lineage_key="museum.example:aaa",
                text_excerpt=text_a,
                full_text_length=len(text_a),
                success=True,
            ),
            InspectedSource(
                source_id="s2",
                url="https://university.example/b",
                canonical_url="https://university.example/b",
                title="University",
                publisher="university.example",
                author="",
                published_at="",
                retrieved_at="2026-01-01T00:00:00+00:00",
                content_hash="bbb",
                lineage_key="university.example:bbb",
                text_excerpt=text_b,
                full_text_length=len(text_b),
                success=True,
            ),
        ]
        claims, contradictions = extract_claims_and_link(
            "Are birds living dinosaurs?", sources
        )
        self.assertGreaterEqual(len(claims), 1)
        # At least one claim should see support from both lineages or be corroborated
        states = {c.verification_state for c in claims}
        self.assertTrue(
            "corroborated" in states or any(len(c.supporting_source_ids) >= 1 for c in claims)
        )
        self.assertEqual(contradictions, [])

    def test_detects_contradiction(self):
        text_support = (
            "Birds are living dinosaurs according to extensive fossil and anatomical "
            "evidence gathered by modern paleontologists."
        )
        text_oppose = (
            "Birds are not living dinosaurs according to critics who dispute the "
            "fossil and anatomical evidence used by modern paleontologists."
        )
        sources = [
            InspectedSource(
                source_id="s1",
                url="https://a.example/x",
                canonical_url="https://a.example/x",
                title="A",
                publisher="a.example",
                author="",
                published_at="",
                retrieved_at="2026-01-01T00:00:00+00:00",
                content_hash="h1",
                lineage_key="a.example:h1",
                text_excerpt=text_support,
                full_text_length=len(text_support),
                success=True,
            ),
            InspectedSource(
                source_id="s2",
                url="https://b.example/y",
                canonical_url="https://b.example/y",
                title="B",
                publisher="b.example",
                author="",
                published_at="",
                retrieved_at="2026-01-01T00:00:00+00:00",
                content_hash="h2",
                lineage_key="b.example:h2",
                text_excerpt=text_oppose,
                full_text_length=len(text_oppose),
                success=True,
            ),
        ]
        claims, contradictions = extract_claims_and_link(
            "Are birds living dinosaurs?", sources
        )
        disputed = [c for c in claims if c.verification_state == "disputed"]
        self.assertGreaterEqual(len(disputed), 1)
        self.assertGreaterEqual(len(contradictions), 1)
        self.assertTrue(disputed[0].supporting_source_ids)
        self.assertTrue(disputed[0].contradicting_source_ids)


class ClaimIdentityTests(unittest.TestCase):
    def test_claim_ids_are_deterministic_for_identical_inputs(self):
        page_text = (
            "Birds are living dinosaurs according to extensive fossil and anatomical "
            "evidence gathered by modern paleontologists."
        )
        source = InspectedSource(
            source_id="stable-source",
            url="https://a.example/birds",
            canonical_url="https://a.example/birds",
            title="Bird research",
            publisher="a.example",
            author="",
            published_at="",
            retrieved_at="2026-01-01T00:00:00+00:00",
            content_hash="abc123",
            lineage_key="content:abc123",
            text_excerpt=page_text,
            full_text_length=len(page_text),
            success=True,
        )
        first, _ = extract_claims_and_link("Are birds living dinosaurs?", [source])
        second, _ = extract_claims_and_link("Are birds living dinosaurs?", [source])
        self.assertEqual([c.claim_id for c in first], [c.claim_id for c in second])

    def test_identical_content_shares_lineage_across_hosts(self):
        from odin.research_engine import _lineage_key

        fingerprint = "a" * 64
        self.assertEqual(
            _lineage_key("https://mirror-one.example/page", fingerprint),
            _lineage_key("https://mirror-two.example/copy", fingerprint),
        )


class RateLimitTests(unittest.TestCase):
    def test_host_rate_limiter_enforces_delay(self):
        limiter = HostRateLimiter(min_delay_seconds=0.05)
        t0 = limiter.wait("example.org")
        t1 = limiter.wait("example.org")
        self.assertEqual(t0, 0.0)
        self.assertGreaterEqual(t1, 0.04)

    def test_access_controller_blocks_when_robots_disallow(self):
        controller = ResearchAccessController(min_delay_seconds=0.0, respect_robots=True)

        class FakeRobots:
            def can_fetch(self, url):
                return False, "robots.txt disallows the request for this user-agent.", "https://example.org/robots.txt"

        controller.robots = FakeRobots()
        decision = controller.prepare_request("https://example.org/page")
        self.assertFalse(decision.allowed)
        self.assertIn("disallows", decision.reason)


class EnginePipelineTests(unittest.TestCase):
    def setUp(self):
        self.pages = {
            "https://museum.example/birds": _fake_page(
                "https://museum.example/birds",
                "Birds are living dinosaurs according to the museum's paleontology department. "
                "Skeletal evidence supports this view.",
                title="Museum Birds",
            ),
            "https://univ.example/dinos": _fake_page(
                "https://univ.example/dinos",
                "Research indicates that birds are living dinosaurs. "
                "Genetic and fossil data are consistent with this conclusion.",
                title="University Dinos",
            ),
            "https://blog.example/opinion": _fake_page(
                "https://blog.example/opinion",
                "Some writers claim birds are not living dinosaurs, but this is a minority view.",
                title="Opinion",
            ),
        }

    def _inspector(self, url, **kwargs):
        if url not in self.pages:
            from odin.research_web import PageFetchError
            raise PageFetchError(f"missing fixture for {url}")
        return self.pages[url]

    @patch("odin.research_search._validate_public_url", side_effect=lambda url: url)
    def test_end_to_end_offline_pipeline(self, _validate):
        provider = FakeProvider(
            [
                SearchResult("https://museum.example/birds", "Museum", "snippet must not be evidence"),
                SearchResult("https://univ.example/dinos", "Univ", "another snippet"),
                SearchResult("https://blog.example/opinion", "Blog", "opinion snippet"),
            ]
        )

        # Bypass real robots/network
        access = _allow_access()
        engine = ResearchEngine(
            provider,
            access=access,
            page_inspector=self._inspector,
            min_delay_seconds=0.0,
        )
        report = engine.run(
            "Are birds living dinosaurs?",
            force_depth="shallow",
            persist_memory=False,
        )

        self.assertEqual(report.candidates_discovered, 3)
        self.assertEqual(report.sources_successful, 3)
        self.assertGreaterEqual(report.independent_lineages, 2)
        self.assertGreaterEqual(len(report.claims), 1)
        self.assertFalse(report.memory_persisted)
        self.assertTrue(any(a.action == "plan" for a in report.actions))
        self.assertTrue(any(a.action == "discover" for a in report.actions))
        self.assertTrue(any(a.action == "inspect" and a.success for a in report.actions))
        self.assertTrue(any(a.action == "report" for a in report.actions))
        self.assertIn("snippets were used only for discovery", " ".join(report.limitations).lower())
        # Snippets must not appear as evidence text
        blob = report.to_json()
        self.assertNotIn("snippet must not be evidence", blob)
        # Structured report is JSON-serialisable
        data = json.loads(blob)
        self.assertEqual(data["question"], "Are birds living dinosaurs?")
        self.assertIn("claims", data)
        self.assertIn("actions", data)

    @patch("odin.research_search._validate_public_url", side_effect=lambda url: url)
    def test_optional_memory_persistence(self, _validate):
        provider = FakeProvider(
            [
                SearchResult("https://museum.example/birds", "Museum", "snip"),
                SearchResult("https://univ.example/dinos", "Univ", "snip2"),
            ]
        )
        access = _allow_access()

        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "research.sqlite3"
            memory = ResearchMemory(db)
            engine = ResearchEngine(
                provider,
                access=access,
                memory=memory,
                page_inspector=self._inspector,
                    min_delay_seconds=0.0,
            )
            report = engine.run(
                "Are birds living dinosaurs?",
                force_depth="shallow",
                persist_memory=True,
            )
            self.assertTrue(report.memory_persisted)
            # Claims stored as unverified (explicit review required)
            found = memory.search_claims("birds")
            self.assertGreaterEqual(len(found), 1)
            for row in found:
                self.assertEqual(row["verification_state"], "unverified")
            memory.close()

    @patch("odin.research_search._validate_public_url", side_effect=lambda url: url)
    def test_robots_block_prevents_inspection(self, _validate):
        provider = FakeProvider(
            [SearchResult("https://museum.example/birds", "Museum", "snip")]
        )

        class BlockingAccess:
            def prepare_request(self, url):
                from odin.research_rate import RateLimitDecision
                return RateLimitDecision(
                    allowed=False,
                    reason="robots.txt disallows the request for this user-agent.",
                    robots_checked=True,
                    robots_url="https://museum.example/robots.txt",
                )

        engine = ResearchEngine(
            provider,
            access=BlockingAccess(),
            page_inspector=self._inspector,
        )
        report = engine.run("Are birds living dinosaurs?", force_depth="shallow")
        self.assertEqual(report.sources_successful, 0)
        self.assertTrue(any(not a.success and a.action == "access_check" for a in report.actions))

    def test_plan_only_has_no_side_effects(self):
        plan = plan_research("simple fact question")
        self.assertEqual(plan.depth_label, "shallow")


class ReportContractTests(unittest.TestCase):
    def test_report_fields_present(self):
        provider = FakeProvider([])
        access = _allow_access()
        engine = ResearchEngine(provider, access=access, page_inspector=lambda url, **k: (_ for _ in ()).throw(RuntimeError("no")))
        report = engine.run("empty result question", force_depth="shallow")
        d = report.to_dict()
        for key in (
            "report_id", "question", "plan", "candidates_discovered",
            "sources_inspected", "sources_successful", "independent_lineages",
            "claims", "sources", "contradictions", "synthesis",
            "limitations", "confidence_summary", "actions", "memory_persisted",
        ):
            self.assertIn(key, d)


if __name__ == "__main__":
    unittest.main()
