"""Autonomous research engine for ODIN.

End-to-end pipeline:
  plan → discover candidates → inspect pages (with robots + rate limits)
  → extract claims → link evidence → track independence / contradictions
  → produce structured report → optional persistence in ResearchMemory.

Search snippets are never treated as evidence. Uncertain claims stay uncertain.
No connection to neural-model training.
"""

from __future__ import annotations

import hashlib
import json
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from .research_memory import ResearchMemory
from .research_rate import ResearchAccessController
from .research_search import SearchProvider, SearchResult, discover_sources
from .research_web import PageFetchError, inspect_page


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class ResearchAction:
    timestamp: str
    action: str
    detail: str
    url: Optional[str] = None
    success: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExtractedClaim:
    claim_id: str
    text: str
    topic: str
    verification_state: str  # unverified | corroborated | disputed
    confidence_rationale: str
    supporting_source_ids: list[str] = field(default_factory=list)
    contradicting_source_ids: list[str] = field(default_factory=list)
    mentioning_source_ids: list[str] = field(default_factory=list)
    excerpts: dict[str, str] = field(default_factory=dict)  # source_id -> excerpt


@dataclass
class InspectedSource:
    source_id: str
    url: str
    canonical_url: str
    title: str
    publisher: str
    author: str
    published_at: str
    retrieved_at: str
    content_hash: str
    lineage_key: str
    text_excerpt: str
    full_text_length: int
    success: bool
    error: Optional[str] = None


@dataclass
class ResearchPlan:
    question: str
    target_sources: int
    max_candidates: int
    depth_label: str  # shallow | standard | deep
    rationale: str
    focus_terms: list[str]


@dataclass
class ResearchReport:
    report_id: str
    question: str
    created_at: str
    plan: ResearchPlan
    candidates_discovered: int
    sources_inspected: int
    sources_successful: int
    independent_lineages: int
    claims: list[ExtractedClaim]
    sources: list[InspectedSource]
    contradictions: list[dict[str, Any]]
    synthesis: str
    limitations: list[str]
    confidence_summary: str
    actions: list[ResearchAction]
    memory_persisted: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


# ---------------------------------------------------------------------------
# Adaptive planner
# ---------------------------------------------------------------------------

_DISPUTE_HINTS = re.compile(
    r"\b(still|exist|best|worst|true|false|myth|hoax|controversial|debate|"
    r"disputed|claimed|alleged|vs\.?|versus|really|actually|proof|evidence)\b",
    re.IGNORECASE,
)
_BROAD_HINTS = re.compile(
    r"\b(history|overview|compare|difference|impact|cause|effect|why|how|"
    r"relationship|evolution|future|all|many|various)\b",
    re.IGNORECASE,
)


def plan_research(question: str, *, force_depth: Optional[str] = None) -> ResearchPlan:
    """Deterministic adaptive research plan from the question text only."""
    q = (question or "").strip()
    if not q:
        raise ValueError("question must be a non-empty string.")
    if len(q) > 2000:
        raise ValueError("question cannot exceed 2000 characters.")

    terms = sorted(
        {t.lower() for t in re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", q) if len(t) > 2}
    )[:12]

    if force_depth in {"shallow", "standard", "deep"}:
        depth = force_depth
    else:
        score = 0
        if _DISPUTE_HINTS.search(q):
            score += 2
        if _BROAD_HINTS.search(q):
            score += 1
        if len(q) > 120 or len(terms) > 8:
            score += 1
        if score >= 3:
            depth = "deep"
        elif score >= 1:
            depth = "standard"
        else:
            depth = "shallow"

    if depth == "deep":
        target, max_c, rationale = 18, 30, (
            "Question shows breadth or potential dispute; targeting broader independent coverage."
        )
    elif depth == "standard":
        target, max_c, rationale = 10, 18, (
            "Standard depth for a typical factual question."
        )
    else:
        target, max_c, rationale = 5, 10, (
            "Narrow or well-scoped question; limited inspection target."
        )

    return ResearchPlan(
        question=q,
        target_sources=target,
        max_candidates=max_c,
        depth_label=depth,
        rationale=rationale,
        focus_terms=terms,
    )


# ---------------------------------------------------------------------------
# Deterministic claim extraction & evidence linking
# ---------------------------------------------------------------------------

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])")
_CLAIM_SIGNAL = re.compile(
    r"\b(is|are|was|were|has|have|had|can|cannot|will|may|might|"
    r"according|evidence|study|research|found|shows|indicates|means|"
    r"defined|called|known|exist|exists|extinct|living)\b",
    re.IGNORECASE,
)
_NEGATION = re.compile(
    r"\b(not|no|never|none|neither|nor|without|lack|absent|false|myth|hoax|"
    r"disproven|debunked|incorrect|wrong)\b",
    re.IGNORECASE,
)


def _normalize_claim_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _sentence_candidates(text: str, limit: int = 40) -> list[str]:
    if not text:
        return []
    parts = _SENTENCE_SPLIT.split(text)
    out = []
    for part in parts:
        s = _normalize_claim_text(part)
        if 40 <= len(s) <= 400 and _CLAIM_SIGNAL.search(s):
            out.append(s)
        if len(out) >= limit:
            break
    return out


def _topic_from_question(question: str) -> str:
    words = re.findall(r"[A-Za-z][A-Za-z0-9\-]{2,}", question)
    return " ".join(words[:6]).lower() if words else "general"


def _lineage_key(url: str, content_hash: str) -> str:
    # Exact content fingerprints group identical mirrors across different hosts.
    # Near-duplicates require a separate similarity analysis.
    if content_hash:
        return f"content:{content_hash.lower()}"
    return (urlsplit(url).hostname or "unknown").lower()


def _source_id(url: str, content_hash: str) -> str:
    material = f"{url}\n{content_hash or ''}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


def _overlap_score(claim: str, excerpt: str) -> float:
    c_tokens = set(re.findall(r"[a-z0-9]+", claim.lower()))
    e_tokens = set(re.findall(r"[a-z0-9]+", excerpt.lower()))
    if not c_tokens or not e_tokens:
        return 0.0
    inter = len(c_tokens & e_tokens)
    return inter / max(len(c_tokens), 1)


def extract_claims_and_link(
    question: str,
    inspected: list[InspectedSource],
    *,
    max_claims: int = 12,
) -> tuple[list[ExtractedClaim], list[dict[str, Any]]]:
    """
    Deterministic claim extraction from inspected page text.
    Links evidence by lexical overlap. Never uses search snippets.
    """
    topic = _topic_from_question(question)
    question_tokens = set(re.findall(r"[a-z0-9]+", question.lower()))

    # Collect candidate claim sentences across sources, preferring those
    # that share vocabulary with the question.
    scored: list[tuple[float, str, InspectedSource]] = []
    for src in inspected:
        if not src.success or not src.text_excerpt:
            continue
        for sent in _sentence_candidates(src.text_excerpt):
            score = _overlap_score(question, sent)
            if score < 0.15 and not (question_tokens & set(re.findall(r"[a-z0-9]+", sent.lower()))):
                continue
            scored.append((score, sent, src))

    scored.sort(key=lambda item: (-item[0], item[1]))

    # Deduplicate near-identical claims
    claims: list[ExtractedClaim] = []
    seen_norm: set[str] = set()
    for score, sent, _src in scored:
        key = re.sub(r"[^a-z0-9]+", "", sent.lower())[:160]
        if key in seen_norm:
            continue
        seen_norm.add(key)
        claims.append(
            ExtractedClaim(
                claim_id=hashlib.sha256(
                    f"{topic}\n{_normalize_claim_text(sent).lower()}".encode("utf-8")
                ).hexdigest(),
                text=sent,
                topic=topic,
                verification_state="unverified",
                confidence_rationale=(
                    "Claim extracted from inspected page text by deterministic "
                    "sentence selection; not yet independently reviewed."
                ),
            )
        )
        if len(claims) >= max_claims:
            break

    # Link evidence from all successful sources
    for claim in claims:
        claim_neg = bool(_NEGATION.search(claim.text))
        for src in inspected:
            if not src.success or not src.text_excerpt:
                continue
            # Find best overlapping sentence in this source
            best_sent = ""
            best_score = 0.0
            for sent in _sentence_candidates(src.text_excerpt, limit=60):
                sc = _overlap_score(claim.text, sent)
                if sc > best_score:
                    best_score = sc
                    best_sent = sent
            if best_score < 0.25:
                # Still record a weak mention if domain keywords match
                if _overlap_score(claim.text, src.text_excerpt[:1500]) >= 0.12:
                    claim.mentioning_source_ids.append(src.source_id)
                    claim.excerpts[src.source_id] = src.text_excerpt[:280]
                continue

            excerpt = best_sent[:500]
            claim.excerpts[src.source_id] = excerpt
            src_neg = bool(_NEGATION.search(best_sent))
            if claim_neg == src_neg:
                claim.supporting_source_ids.append(src.source_id)
            else:
                claim.contradicting_source_ids.append(src.source_id)

        # Update verification state from independent lineages
        support_lineages = {
            next(
                (s.lineage_key for s in inspected if s.source_id == sid),
                sid,
            )
            for sid in claim.supporting_source_ids
        }
        contradict_lineages = {
            next(
                (s.lineage_key for s in inspected if s.source_id == sid),
                sid,
            )
            for sid in claim.contradicting_source_ids
        }
        n_support = len(support_lineages)
        n_contradict = len(contradict_lineages)

        if n_contradict > 0 and n_support > 0:
            claim.verification_state = "disputed"
            claim.confidence_rationale = (
                f"Disputed: {n_support} supporting lineage(s) and "
                f"{n_contradict} contradicting lineage(s) from inspected pages."
            )
        elif n_support >= 2:
            claim.verification_state = "corroborated"
            claim.confidence_rationale = (
                f"Corroborated by {n_support} independent lineage(s) "
                f"from inspected page text. Still subject to source quality review."
            )
        elif n_support == 1:
            claim.verification_state = "unverified"
            claim.confidence_rationale = (
                "Single supporting lineage from inspected text; "
                "treat as provisional."
            )
        else:
            claim.verification_state = "unverified"
            claim.confidence_rationale = (
                "No clear supporting inspected evidence linked; claim remains uncertain."
            )

    contradictions = []
    for claim in claims:
        if claim.verification_state == "disputed":
            contradictions.append(
                {
                    "claim_id": claim.claim_id,
                    "claim": claim.text,
                    "supporting_sources": claim.supporting_source_ids,
                    "contradicting_sources": claim.contradicting_source_ids,
                    "rationale": claim.confidence_rationale,
                }
            )

    return claims, contradictions


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class ResearchEngine:
    """Orchestrates discovery, inspection, claim extraction and reporting."""

    def __init__(
        self,
        provider: SearchProvider,
        *,
        access: Optional[ResearchAccessController] = None,
        memory: Optional[ResearchMemory] = None,
        page_inspector: Optional[Callable[..., dict]] = None,
        min_delay_seconds: float = 1.0,
    ):
        if provider is None or not callable(getattr(provider, "search", None)):
            raise TypeError("provider must implement search(query, *, limit=...).")
        self.provider = provider
        self.access = access or ResearchAccessController(
            min_delay_seconds=min_delay_seconds,
        )
        self.memory = memory
        self.page_inspector = page_inspector or inspect_page
        self.actions: list[ResearchAction] = []

    def _log(self, action: str, detail: str, *, url: Optional[str] = None,
             success: bool = True, **extra: Any) -> None:
        self.actions.append(
            ResearchAction(
                timestamp=_now(),
                action=action,
                detail=detail,
                url=url,
                success=success,
                extra=extra,
            )
        )

    def run(
        self,
        question: str,
        *,
        force_depth: Optional[str] = None,
        persist_memory: bool = False,
        max_inspect: Optional[int] = None,
    ) -> ResearchReport:
        self.actions = []
        plan = plan_research(question, force_depth=force_depth)
        self._log("plan", plan.rationale, depth=plan.depth_label,
                  target_sources=plan.target_sources)

        # Discovery — snippets are candidates only
        try:
            candidates = discover_sources(
                question, self.provider, limit=plan.max_candidates
            )
        except Exception as exc:
            self._log("discover", f"Discovery failed: {exc}", success=False)
            candidates = []
        self._log(
            "discover",
            f"Discovered {len(candidates)} unique candidate URL(s).",
            count=len(candidates),
        )

        inspect_limit = max_inspect if max_inspect is not None else plan.target_sources
        inspected: list[InspectedSource] = []

        for candidate in candidates:
            if len([s for s in inspected if s.success]) >= inspect_limit:
                break
            url = candidate.url
            decision = self.access.prepare_request(url)
            self._log(
                "access_check",
                decision.reason,
                url=url,
                success=decision.allowed,
                delay_applied=decision.delay_applied,
                robots_checked=decision.robots_checked,
            )
            if not decision.allowed:
                inspected.append(
                    InspectedSource(
                        source_id=_source_id(url, ""),
                        url=url,
                        canonical_url=url,
                        title=candidate.title or "",
                        publisher="",
                        author="",
                        published_at="",
                        retrieved_at=_now(),
                        content_hash="",
                        lineage_key=(urlsplit(url).hostname or "unknown").lower(),
                        text_excerpt="",
                        full_text_length=0,
                        success=False,
                        error=decision.reason,
                    )
                )
                continue

            try:
                page = self.page_inspector(url)
                text = page.get("text") or ""
                content_hash = page.get("content_sha256") or hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest()
                canonical = page.get("canonical_url") or url
                lineage = _lineage_key(canonical, content_hash)
                source_id = _source_id(canonical, content_hash)
                # Keep a bounded excerpt for claim work; full text length is recorded.
                excerpt = text[:8000]
                src = InspectedSource(
                    source_id=source_id,
                    url=url,
                    canonical_url=canonical,
                    title=page.get("title") or candidate.title or "",
                    publisher=(urlsplit(canonical).hostname or ""),
                    author=page.get("author") or "",
                    published_at=page.get("published_at") or "",
                    retrieved_at=_now(),
                    content_hash=content_hash,
                    lineage_key=lineage,
                    text_excerpt=excerpt,
                    full_text_length=len(text),
                    success=True,
                )
                inspected.append(src)
                self._log(
                    "inspect",
                    f"Inspected page ({len(text)} chars).",
                    url=url,
                    title=src.title,
                    content_hash=content_hash,
                )
            except (PageFetchError, ValueError, OSError, TypeError) as exc:
                inspected.append(
                    InspectedSource(
                        source_id=_source_id(url, ""),
                        url=url,
                        canonical_url=url,
                        title=candidate.title or "",
                        publisher="",
                        author="",
                        published_at="",
                        retrieved_at=_now(),
                        content_hash="",
                        lineage_key=(urlsplit(url).hostname or "unknown").lower(),
                        text_excerpt="",
                        full_text_length=0,
                        success=False,
                        error=str(exc),
                    )
                )
                self._log("inspect", f"Inspection failed: {exc}", url=url, success=False)

        successful = [s for s in inspected if s.success]
        lineages = {s.lineage_key for s in successful}

        claims, contradictions = extract_claims_and_link(question, inspected)
        self._log(
            "extract",
            f"Extracted {len(claims)} claim(s); {len(contradictions)} disputed.",
            claims=len(claims),
            disputed=len(contradictions),
        )

        memory_persisted = False
        if persist_memory and self.memory is not None:
            memory_persisted = self._persist(successful, claims)
            self._log("persist", f"Memory persistence: {memory_persisted}")

        synthesis, confidence, limitations = self._synthesize(
            question, plan, successful, claims, contradictions, lineages
        )

        report_id = uuid.uuid4().hex
        self._log("report", f"Report {report_id} complete.")
        report = ResearchReport(
            report_id=report_id,
            question=question,
            created_at=_now(),
            plan=plan,
            candidates_discovered=len(candidates),
            sources_inspected=len(inspected),
            sources_successful=len(successful),
            independent_lineages=len(lineages),
            claims=claims,
            sources=inspected,
            contradictions=contradictions,
            synthesis=synthesis,
            limitations=limitations,
            confidence_summary=confidence,
            actions=list(self.actions),
            memory_persisted=memory_persisted,
        )
        return report

    def _persist(
        self, sources: list[InspectedSource], claims: list[ExtractedClaim]
    ) -> bool:
        if self.memory is None:
            return False
        try:
            id_map: dict[str, str] = {}
            for src in sources:
                sid = self.memory.add_source(
                    url=src.canonical_url or src.url,
                    title=src.title or src.url,
                    publisher=src.publisher,
                    author=src.author,
                    published_at=src.published_at or None,
                    content_hash=src.content_hash or None,
                    lineage_key=src.lineage_key,
                    license_name="unknown",
                    training_use_allowed=False,
                    notes="Imported by ResearchEngine; training use not granted.",
                )
                id_map[src.source_id] = sid
            for claim in claims:
                cid = self.memory.add_claim(
                    claim.text,
                    topic=claim.topic,
                    verification_state="unverified",  # keep uncertain until explicit review
                    confidence_rationale=claim.confidence_rationale,
                )
                for sid in claim.supporting_source_ids:
                    if sid in id_map:
                        self.memory.link_evidence(
                            cid,
                            id_map[sid],
                            stance="supports",
                            excerpt=claim.excerpts.get(sid, ""),
                        )
                for sid in claim.contradicting_source_ids:
                    if sid in id_map:
                        self.memory.link_evidence(
                            cid,
                            id_map[sid],
                            stance="contradicts",
                            excerpt=claim.excerpts.get(sid, ""),
                        )
                for sid in claim.mentioning_source_ids:
                    if sid in id_map and sid not in claim.supporting_source_ids \
                            and sid not in claim.contradicting_source_ids:
                        self.memory.link_evidence(
                            cid,
                            id_map[sid],
                            stance="mentions",
                            excerpt=claim.excerpts.get(sid, ""),
                        )
            return True
        except Exception as exc:
            self._log("persist", f"Persistence failed: {exc}", success=False)
            return False

    def _synthesize(
        self,
        question: str,
        plan: ResearchPlan,
        successful: list[InspectedSource],
        claims: list[ExtractedClaim],
        contradictions: list[dict[str, Any]],
        lineages: set[str],
    ) -> tuple[str, str, list[str]]:
        limitations = [
            "Search snippets were used only for discovery, never as evidence.",
            "Claim extraction is deterministic and heuristic; it can miss nuance or context.",
            "Source quality, primary vs secondary status, and author expertise are not fully scored yet.",
            "robots.txt and rate limits may have reduced coverage.",
        ]
        if not successful:
            limitations.append("No pages were successfully inspected.")
            synthesis = (
                f"No inspected evidence is available for the question: {question!r}. "
                "The answer remains unknown pending successful page inspection."
            )
            confidence = "None — zero successful inspections."
            return synthesis, confidence, limitations

        corroborated = [c for c in claims if c.verification_state == "corroborated"]
        disputed = [c for c in claims if c.verification_state == "disputed"]
        unverified = [c for c in claims if c.verification_state == "unverified"]

        parts = [
            f"Question: {question}",
            f"Plan depth: {plan.depth_label} (target {plan.target_sources} sources).",
            f"Inspected {len(successful)} page(s) across {len(lineages)} independent lineage(s).",
        ]
        if corroborated:
            parts.append("Corroborated claim(s) from inspected text:")
            for c in corroborated[:5]:
                parts.append(f"  - {c.text}")
        if disputed:
            parts.append("Disputed claim(s):")
            for c in disputed[:5]:
                parts.append(f"  - {c.text} ({c.confidence_rationale})")
        if unverified and not corroborated:
            parts.append(
                "Only provisional / single-lineage claims were found; treat answers as uncertain."
            )
        if not claims:
            parts.append(
                "No clear factual claims could be extracted from the inspected text."
            )

        synthesis = "\n".join(parts)
        if disputed:
            confidence = (
                "Low–moderate: contradictions present among inspected sources. "
                "Do not treat any single claim as settled."
            )
        elif len(corroborated) >= 1 and len(lineages) >= 2:
            confidence = (
                "Moderate: at least one claim corroborated across independent lineages. "
                "Still requires human review of source quality."
            )
        else:
            confidence = (
                "Low: limited independent corroboration from inspected pages. "
                "Claims remain provisional."
            )
        return synthesis, confidence, limitations
