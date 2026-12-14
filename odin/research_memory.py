"""Persistent, provenance-aware memory for ODIN research.

This module stores inspected sources, atomic claims, and claim-to-source evidence.
It deliberately does not fetch URLs or decide whether a source is truthful.
"""

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit


VERIFICATION_STATES = {"unverified", "corroborated", "disputed", "expired"}
EVIDENCE_STANCES = {"supports", "contradicts", "mentions"}


def _now():
    return datetime.now(timezone.utc).isoformat()


def _clean_text(value, field, *, required=True, limit=20000):
    if value is None and not required:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field} must be a string.")
    value = value.strip()
    if required and not value:
        raise ValueError(f"{field} cannot be empty.")
    if len(value) > limit:
        raise ValueError(f"{field} exceeds {limit} characters.")
    return value or None


def _validate_url(url):
    url = _clean_text(url, "url", limit=4096)
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("url must be an absolute http:// or https:// URL.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not allowed.")
    return url


def _source_id(url, content_hash):
    material = f"{url}\n{content_hash or ''}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


class ResearchMemory:
    """Local SQLite research store with source provenance and evidence links."""

    def __init__(self, path="data/odin_research.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(self.path)
        self.connection.row_factory = sqlite3.Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.execute("PRAGMA journal_mode = WAL")
        self._create_schema()

    def _create_schema(self):
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS research_sources (
                source_id TEXT PRIMARY KEY,
                url TEXT NOT NULL,
                title TEXT NOT NULL,
                publisher TEXT NOT NULL DEFAULT '',
                author TEXT NOT NULL DEFAULT '',
                source_type TEXT NOT NULL DEFAULT 'web',
                published_at TEXT,
                retrieved_at TEXT NOT NULL,
                content_hash TEXT,
                lineage_key TEXT NOT NULL,
                license_name TEXT NOT NULL DEFAULT 'unknown',
                training_use_allowed INTEGER NOT NULL DEFAULT 0
                    CHECK(training_use_allowed IN (0, 1)),
                notes TEXT NOT NULL DEFAULT ''
            );

            CREATE INDEX IF NOT EXISTS idx_research_sources_lineage
                ON research_sources(lineage_key);
            CREATE INDEX IF NOT EXISTS idx_research_sources_retrieved
                ON research_sources(retrieved_at);

            CREATE TABLE IF NOT EXISTS research_claims (
                claim_id TEXT PRIMARY KEY,
                claim TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT '',
                verification_state TEXT NOT NULL DEFAULT 'unverified'
                    CHECK(verification_state IN
                        ('unverified', 'corroborated', 'disputed', 'expired')),
                confidence_rationale TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                last_checked_at TEXT NOT NULL,
                review_after TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_research_claims_topic
                ON research_claims(topic);
            CREATE INDEX IF NOT EXISTS idx_research_claims_state
                ON research_claims(verification_state);

            CREATE TABLE IF NOT EXISTS claim_evidence (
                claim_id TEXT NOT NULL,
                source_id TEXT NOT NULL,
                stance TEXT NOT NULL
                    CHECK(stance IN ('supports', 'contradicts', 'mentions')),
                excerpt TEXT NOT NULL DEFAULT '',
                locator TEXT NOT NULL DEFAULT '',
                added_at TEXT NOT NULL,
                PRIMARY KEY(claim_id, source_id, stance),
                FOREIGN KEY(claim_id) REFERENCES research_claims(claim_id)
                    ON DELETE CASCADE,
                FOREIGN KEY(source_id) REFERENCES research_sources(source_id)
                    ON DELETE CASCADE
            );

            CREATE INDEX IF NOT EXISTS idx_claim_evidence_source
                ON claim_evidence(source_id);
            """
        )
        self.connection.commit()

    def add_source(
        self, *, url, title, publisher="", author="", source_type="web",
        published_at=None, retrieved_at=None, content_hash=None,
        lineage_key=None, license_name="unknown",
        training_use_allowed=False, notes="",
    ):
        """Store an inspected source. Training reuse is opt-in and separate."""
        url = _validate_url(url)
        title = _clean_text(title, "title", limit=1000)
        publisher = _clean_text(publisher, "publisher", required=False, limit=1000) or ""
        author = _clean_text(author, "author", required=False, limit=1000) or ""
        source_type = _clean_text(source_type, "source_type", limit=100)
        license_name = _clean_text(license_name, "license_name", limit=500)
        notes = _clean_text(notes, "notes", required=False) or ""
        if not isinstance(training_use_allowed, bool):
            raise ValueError("training_use_allowed must be a boolean.")
        if content_hash is not None:
            content_hash = _clean_text(content_hash, "content_hash", limit=128)
        retrieved_at = retrieved_at or _now()
        lineage_key = lineage_key or (urlsplit(url).hostname or "").lower()
        lineage_key = _clean_text(lineage_key, "lineage_key", limit=500)
        source_id = _source_id(url, content_hash)

        self.connection.execute(
            """
            INSERT INTO research_sources (
                source_id, url, title, publisher, author, source_type,
                published_at, retrieved_at, content_hash, lineage_key,
                license_name, training_use_allowed, notes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                title=excluded.title,
                publisher=excluded.publisher,
                author=excluded.author,
                source_type=excluded.source_type,
                published_at=excluded.published_at,
                retrieved_at=excluded.retrieved_at,
                lineage_key=excluded.lineage_key,
                license_name=excluded.license_name,
                training_use_allowed=excluded.training_use_allowed,
                notes=excluded.notes
            """,
            (
                source_id, url, title, publisher, author, source_type,
                published_at, retrieved_at, content_hash, lineage_key,
                license_name, int(training_use_allowed), notes,
            ),
        )
        self.connection.commit()
        return source_id

    def add_claim(
        self, claim, *, topic="", verification_state="unverified",
        confidence_rationale="", review_days=None,
    ):
        """Add an atomic claim. It remains unverified until explicitly reviewed."""
        import uuid

        claim = _clean_text(claim, "claim", limit=5000)
        topic = _clean_text(topic, "topic", required=False, limit=500) or ""
        confidence_rationale = _clean_text(
            confidence_rationale, "confidence_rationale",
            required=False, limit=5000,
        ) or ""
        if verification_state not in VERIFICATION_STATES:
            raise ValueError(
                f"verification_state must be one of {sorted(VERIFICATION_STATES)}."
            )
        if review_days is not None and (
            not isinstance(review_days, int) or review_days < 1
        ):
            raise ValueError("review_days must be a positive integer.")
        now = datetime.now(timezone.utc)
        review_after = (
            (now + timedelta(days=review_days)).isoformat()
            if review_days is not None else None
        )
        claim_id = uuid.uuid4().hex
        self.connection.execute(
            """
            INSERT INTO research_claims (
                claim_id, claim, topic, verification_state,
                confidence_rationale, created_at, last_checked_at, review_after
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                claim_id, claim, topic, verification_state,
                confidence_rationale, now.isoformat(), now.isoformat(), review_after,
            ),
        )
        self.connection.commit()
        return claim_id

    def link_evidence(self, claim_id, source_id, *, stance, excerpt="", locator=""):
        """Attach a source to a claim as supporting, contradicting, or mentioning it."""
        if stance not in EVIDENCE_STANCES:
            raise ValueError(f"stance must be one of {sorted(EVIDENCE_STANCES)}.")
        excerpt = _clean_text(excerpt, "excerpt", required=False, limit=10000) or ""
        locator = _clean_text(locator, "locator", required=False, limit=2000) or ""
        try:
            self.connection.execute(
                """
                INSERT INTO claim_evidence
                    (claim_id, source_id, stance, excerpt, locator, added_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(claim_id, source_id, stance) DO UPDATE SET
                    excerpt=excluded.excerpt,
                    locator=excluded.locator,
                    added_at=excluded.added_at
                """,
                (claim_id, source_id, stance, excerpt, locator, _now()),
            )
            self.connection.commit()
        except sqlite3.IntegrityError as error:
            raise KeyError("Claim or source does not exist.") from error

    def set_claim_status(self, claim_id, state, *, rationale="", review_days=None):
        if state not in VERIFICATION_STATES:
            raise ValueError(f"state must be one of {sorted(VERIFICATION_STATES)}.")
        rationale = _clean_text(rationale, "rationale", required=False, limit=5000) or ""
        if review_days is not None and (
            not isinstance(review_days, int) or review_days < 1
        ):
            raise ValueError("review_days must be a positive integer.")
        now = datetime.now(timezone.utc)
        review_after = (
            (now + timedelta(days=review_days)).isoformat()
            if review_days is not None else None
        )
        cursor = self.connection.execute(
            """
            UPDATE research_claims
            SET verification_state=?, confidence_rationale=?,
                last_checked_at=?, review_after=?
            WHERE claim_id=?
            """,
            (state, rationale, now.isoformat(), review_after, claim_id),
        )
        self.connection.commit()
        if cursor.rowcount == 0:
            raise KeyError(f"Claim not found: {claim_id}")

    def search_claims(self, query, *, limit=20, include_expired=False):
        query = _clean_text(query, "query", limit=1000)
        if not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500.")
        sql = """
            SELECT c.claim_id, c.claim, c.topic, c.verification_state,
                   c.confidence_rationale, c.created_at, c.last_checked_at,
                   c.review_after,
                   COUNT(DISTINCT CASE WHEN e.stance='supports'
                       THEN s.lineage_key END) AS supporting_lineages,
                   COUNT(DISTINCT CASE WHEN e.stance='contradicts'
                       THEN s.lineage_key END) AS contradicting_lineages,
                   COUNT(DISTINCT e.source_id) AS source_count
            FROM research_claims c
            LEFT JOIN claim_evidence e ON e.claim_id=c.claim_id
            LEFT JOIN research_sources s ON s.source_id=e.source_id
            WHERE (c.claim LIKE ? OR c.topic LIKE ?)
        """
        params = [f"%{query}%", f"%{query}%"]
        if not include_expired:
            sql += " AND c.verification_state != 'expired'"
        sql += """
            GROUP BY c.claim_id
            ORDER BY c.last_checked_at DESC
            LIMIT ?
        """
        params.append(limit)
        rows = self.connection.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    def get_claim(self, claim_id):
        row = self.connection.execute(
            "SELECT * FROM research_claims WHERE claim_id=?", (claim_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"Claim not found: {claim_id}")
        result = dict(row)
        evidence = self.connection.execute(
            """
            SELECT e.stance, e.excerpt, e.locator, e.added_at,
                   s.source_id, s.url, s.title, s.publisher, s.author,
                   s.source_type, s.published_at, s.retrieved_at,
                   s.lineage_key, s.license_name, s.training_use_allowed
            FROM claim_evidence e
            JOIN research_sources s ON s.source_id=e.source_id
            WHERE e.claim_id=?
            ORDER BY s.lineage_key, s.title
            """,
            (claim_id,),
        ).fetchall()
        result["evidence"] = [dict(item) for item in evidence]
        return result

    def mark_review_due_expired(self, *, now=None):
        """Mark records past their review date as expired; never delete evidence."""
        now = now or _now()
        cursor = self.connection.execute(
            """
            UPDATE research_claims
            SET verification_state='expired'
            WHERE review_after IS NOT NULL AND review_after <= ?
              AND verification_state != 'expired'
            """,
            (now,),
        )
        self.connection.commit()
        return cursor.rowcount

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Search ODIN's local, provenance-aware research memory."
    )
    parser.add_argument("--db", default="data/odin_research.sqlite3")
    commands = parser.add_subparsers(dest="command", required=True)
    search_parser = commands.add_parser("search", help="Search stored research claims.")
    search_parser.add_argument("query")
    search_parser.add_argument("--limit", type=int, default=20)
    show_parser = commands.add_parser("show", help="Show a claim and its evidence.")
    show_parser.add_argument("claim_id")
    expire_parser = commands.add_parser(
        "expire-due", help="Mark claims past their review date as expired."
    )
    args = parser.parse_args()
    try:
        with ResearchMemory(args.db) as memory:
            if args.command == "search":
                for claim in memory.search_claims(args.query, limit=args.limit):
                    print(json.dumps(claim, ensure_ascii=False))
            elif args.command == "show":
                print(json.dumps(memory.get_claim(args.claim_id), ensure_ascii=False, indent=2))
            elif args.command == "expire-due":
                print(f"Claims marked expired: {memory.mark_review_due_expired()}")
    except (OSError, sqlite3.Error, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
