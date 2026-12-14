"""Rate limiting and robots.txt handling for ODIN public research.

Respects robots.txt and applies a simple per-host delay.
robots.txt fetches use the same public-URL / SSRF protections as research_web.
ODIN does not offer a switch to ignore robots.txt.
Failures to fetch robots.txt are treated conservatively (allow the request
but record the limitation).
"""

from __future__ import annotations

import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from collections import defaultdict
from dataclasses import dataclass
from typing import Optional

from .research_web import (
    DEFAULT_USER_AGENT as WEB_USER_AGENT,
    PageFetchError,
    _SafeRedirectHandler,
    _validate_public_url,
)


DEFAULT_USER_AGENT = WEB_USER_AGENT
DEFAULT_MIN_DELAY_SECONDS = 1.0
DEFAULT_ROBOTS_TIMEOUT = 5.0
MAX_ROBOTS_BYTES = 512 * 1024


@dataclass
class RateLimitDecision:
    allowed: bool
    reason: str
    delay_applied: float = 0.0
    robots_checked: bool = False
    robots_url: Optional[str] = None


class HostRateLimiter:
    """Thread-safe per-host minimum delay between requests."""

    def __init__(self, min_delay_seconds: float = DEFAULT_MIN_DELAY_SECONDS):
        if not isinstance(min_delay_seconds, (int, float)) or min_delay_seconds < 0:
            raise ValueError("min_delay_seconds must be non-negative.")
        self.min_delay_seconds = float(min_delay_seconds)
        self._last_request: dict[str, float] = defaultdict(float)
        self._lock = threading.Lock()

    def wait(self, host: str) -> float:
        """Sleep if needed so consecutive requests to the same host are spaced."""
        host = (host or "").lower()
        with self._lock:
            now = time.monotonic()
            last = self._last_request[host]
            wait_for = self.min_delay_seconds - (now - last)
            if wait_for > 0:
                time.sleep(wait_for)
                applied = wait_for
            else:
                applied = 0.0
            self._last_request[host] = time.monotonic()
            return applied


class RobotsChecker:
    """Fetch and cache robots.txt decisions for a user-agent.

    Fetches go through the same public-URL validation and safe-redirect
    handler used by research_web.inspect_page.
    """

    def __init__(
        self,
        *,
        user_agent: str = DEFAULT_USER_AGENT,
        timeout: float = DEFAULT_ROBOTS_TIMEOUT,
        cache_ttl_seconds: float = 3600.0,
    ):
        if not isinstance(user_agent, str) or not user_agent.strip():
            raise ValueError("user_agent must be a non-empty string.")
        if not isinstance(timeout, (int, float)) or timeout <= 0:
            raise ValueError("timeout must be positive.")
        self.user_agent = user_agent.strip()
        self.timeout = float(timeout)
        self.cache_ttl_seconds = float(cache_ttl_seconds)
        self._cache: dict[str, tuple[float, urllib.robotparser.RobotFileParser]] = {}
        self._lock = threading.Lock()

    def _robots_url(self, base_url: str) -> str:
        # Validate the page URL first so we never build robots.txt for a private host.
        safe = _validate_public_url(base_url)
        parsed = urllib.parse.urlsplit(safe)
        return urllib.parse.urlunsplit(
            (parsed.scheme, parsed.netloc, "/robots.txt", "", "")
        )

    def _fetch_robots_text(self, robots_url: str) -> str:
        """Fetch robots.txt with SSRF protections and redirect validation."""
        safe_robots = _validate_public_url(robots_url)
        request = urllib.request.Request(
            safe_robots,
            headers={
                "User-Agent": self.user_agent,
                "Accept": "text/plain,*/*;q=0.1",
            },
            method="GET",
        )
        opener = urllib.request.build_opener(_SafeRedirectHandler())
        with opener.open(request, timeout=self.timeout) as response:
            # Re-validate final URL after redirects.
            final_url = _validate_public_url(response.geturl())
            if urllib.parse.urlsplit(final_url).path.rstrip("/") != "/robots.txt":
                raise PageFetchError(
                    f"robots.txt request redirected to unexpected path: {final_url}"
                )
            raw = response.read(MAX_ROBOTS_BYTES + 1)
            if len(raw) > MAX_ROBOTS_BYTES:
                raise PageFetchError("robots.txt exceeds size limit.")
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                return raw.decode(charset, errors="replace")
            except LookupError:
                return raw.decode("utf-8", errors="replace")

    def can_fetch(self, url: str) -> tuple[bool, str, Optional[str]]:
        """
        Return (allowed, reason, robots_url).
        On robots.txt fetch failure we allow the request but note the limitation.
        """
        try:
            robots_url = self._robots_url(url)
        except (ValueError, PageFetchError) as error:
            return False, f"URL not eligible for public research: {error}", None

        now = time.monotonic()

        with self._lock:
            cached = self._cache.get(robots_url)
            if cached and (now - cached[0]) < self.cache_ttl_seconds:
                parser = cached[1]
            else:
                parser = urllib.robotparser.RobotFileParser()
                parser.set_url(robots_url)
                try:
                    text = self._fetch_robots_text(robots_url)
                    parser.parse(text.splitlines())
                except (urllib.error.URLError, TimeoutError, OSError, ValueError, PageFetchError):
                    return (
                        True,
                        "robots.txt unavailable; proceeding with caution.",
                        robots_url,
                    )
                self._cache[robots_url] = (now, parser)

        try:
            allowed = parser.can_fetch(self.user_agent, url)
        except Exception:
            return True, "robots.txt parse error; proceeding with caution.", robots_url

        if allowed:
            return True, "robots.txt permits the request.", robots_url
        return False, "robots.txt disallows the request for this user-agent.", robots_url


class ResearchAccessController:
    """Combines robots checks and rate limiting for safe public research.

    robots.txt is always consulted. There is no public bypass switch.
    """

    def __init__(
        self,
        *,
        min_delay_seconds: float = DEFAULT_MIN_DELAY_SECONDS,
        user_agent: str = DEFAULT_USER_AGENT,
        robots_timeout: float = DEFAULT_ROBOTS_TIMEOUT,
    ):
        self.limiter = HostRateLimiter(min_delay_seconds=min_delay_seconds)
        self.robots = RobotsChecker(user_agent=user_agent, timeout=robots_timeout)
        self.user_agent = user_agent

    def prepare_request(self, url: str) -> RateLimitDecision:
        """Check robots and apply rate limit. Returns a decision record."""
        parsed = urllib.parse.urlsplit(url)
        host = (parsed.hostname or "").lower()

        allowed, reason, robots_url = self.robots.can_fetch(url)
        if not allowed:
            return RateLimitDecision(
                allowed=False,
                reason=reason,
                robots_checked=True,
                robots_url=robots_url,
            )

        delay = self.limiter.wait(host)
        return RateLimitDecision(
            allowed=True,
            reason=reason,
            delay_applied=delay,
            robots_checked=True,
            robots_url=robots_url,
        )
