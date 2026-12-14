"""Read-only inspection of public web pages for ODIN research.

This module fetches ordinary public HTTP(S) pages. It does not search the web,
execute page scripts, submit forms, authenticate, or bypass access restrictions.
"""
import hashlib
import ipaddress
import socket
import urllib.error
import urllib.parse
import urllib.request
from html.parser import HTMLParser


DEFAULT_USER_AGENT = "ODIN-ResearchBot/0.1 (+read-only public research)"
DEFAULT_MAX_BYTES = 2 * 1024 * 1024
SKIP_TAGS = {"script", "style", "noscript", "svg", "template"}
ALLOWED_CONTENT_TYPES = {"text/html", "text/plain", "application/xhtml+xml"}


class PageFetchError(RuntimeError):
    """A page could not be safely or successfully inspected."""


def _validate_public_url(url):
    if not isinstance(url, str) or not url.strip():
        raise ValueError("A non-empty URL is required.")
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("Only absolute HTTP(S) URLs are supported.")
    if parsed.username or parsed.password:
        raise ValueError("URLs containing embedded credentials are not allowed.")
    if parsed.port is not None and not 1 <= parsed.port <= 65535:
        raise ValueError("URL port is outside the valid range.")

    host = parsed.hostname.rstrip(".").lower()
    if host == "localhost" or host.endswith(".localhost") or host.endswith(".local"):
        raise ValueError("Local and reserved hostnames are not allowed.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        try:
            addresses = {
                item[4][0]
                for item in socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
            }
        except OSError as error:
            raise PageFetchError(f"Could not resolve host: {host}") from error
        if not addresses:
            raise PageFetchError(f"Host has no address records: {host}")
        for value in addresses:
            ip = ipaddress.ip_address(value.split("%", 1)[0])
            if not ip.is_global:
                raise ValueError("Private, local, and reserved network destinations are blocked.")
    else:
        if not address.is_global:
            raise ValueError("Private, local, and reserved network destinations are blocked.")

    # Remove fragments; they are not sent to the server.
    return urllib.parse.urlunsplit((
        parsed.scheme.lower(), parsed.netloc, parsed.path or "/",
        parsed.query, "",
    ))


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, request, response, code, message, headers, new_url):
        try:
            safe_url = _validate_public_url(new_url)
        except (ValueError, PageFetchError) as error:
            raise PageFetchError(f"Blocked unsafe redirect: {error}") from error
        return super().redirect_request(
            request, response, code, message, headers, safe_url
        )


class _PageParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title_parts = []
        self.text_parts = []
        self.links = []
        self.meta = {}
        self.canonical = None
        self._skip_depth = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        values = {key.lower(): value for key, value in attrs if key}
        tag = tag.lower()
        if tag in SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth:
            return
        if tag == "title":
            self._in_title = True
        if tag == "meta":
            key = (values.get("name") or values.get("property") or "").lower()
            content = values.get("content")
            if key and content:
                self.meta[key] = content.strip()
        if tag == "link" and "canonical" in (values.get("rel") or "").lower().split():
            self.canonical = values.get("href")
        if tag == "a" and values.get("href"):
            self.links.append(values["href"])

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in SKIP_TAGS and self._skip_depth:
            self._skip_depth -= 1
            return
        if tag == "title":
            self._in_title = False
        if not self._skip_depth and tag in {"p", "div", "br", "li", "h1", "h2", "h3", "tr"}:
            self.text_parts.append("\n")

    def handle_data(self, data):
        if self._skip_depth:
            return
        value = " ".join(data.split())
        if not value:
            return
        if self._in_title:
            self.title_parts.append(value)
        else:
            self.text_parts.append(value)


def extract_page(html, page_url):
    """Extract readable text and basic provenance metadata from HTML."""
    if not isinstance(html, str):
        raise TypeError("html must be text.")
    parser = _PageParser()
    parser.feed(html)
    parser.close()
    text = " ".join(" ".join(parser.text_parts).split())
    canonical = urllib.parse.urljoin(page_url, parser.canonical) if parser.canonical else page_url
    return {
        "url": page_url,
        "canonical_url": canonical,
        "title": " ".join(parser.title_parts).strip(),
        "description": parser.meta.get("description", ""),
        "author": parser.meta.get("author", ""),
        "published_at": (
            parser.meta.get("article:published_time")
            or parser.meta.get("datepublished")
            or parser.meta.get("pubdate")
            or ""
        ),
        "text": text,
        "links": [
            urllib.parse.urljoin(page_url, link)
            for link in parser.links
            if urllib.parse.urlsplit(urllib.parse.urljoin(page_url, link)).scheme in {"http", "https"}
        ],
        "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }


def inspect_page(url, *, timeout=12, max_bytes=DEFAULT_MAX_BYTES,
                 user_agent=DEFAULT_USER_AGENT):
    """Fetch and inspect one public page without executing page-provided code."""
    safe_url = _validate_public_url(url)
    if not isinstance(timeout, (int, float)) or timeout <= 0:
        raise ValueError("timeout must be positive.")
    if not isinstance(max_bytes, int) or not 1 <= max_bytes <= 10 * 1024 * 1024:
        raise ValueError("max_bytes must be between 1 byte and 10 MiB.")
    if not isinstance(user_agent, str) or not user_agent.strip():
        raise ValueError("user_agent must be a non-empty string.")

    request = urllib.request.Request(
        safe_url,
        headers={
            "User-Agent": user_agent,
            "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9",
        },
        method="GET",
    )
    opener = urllib.request.build_opener(_SafeRedirectHandler())
    try:
        with opener.open(request, timeout=timeout) as response:
            final_url = _validate_public_url(response.geturl())
            content_type = response.headers.get_content_type().lower()
            if content_type not in ALLOWED_CONTENT_TYPES:
                raise PageFetchError(f"Unsupported content type: {content_type}")
            charset = response.headers.get_content_charset() or "utf-8"
            raw = response.read(max_bytes + 1)
            if len(raw) > max_bytes:
                raise PageFetchError(f"Page exceeds the {max_bytes}-byte inspection limit.")
            try:
                decoded = raw.decode(charset, errors="replace")
            except LookupError:
                decoded = raw.decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise PageFetchError(f"Could not fetch page: {error}") from error

    if content_type == "text/plain":
        text = " ".join(decoded.split())
        return {
            "url": final_url,
            "canonical_url": final_url,
            "title": "",
            "description": "",
            "author": "",
            "published_at": "",
            "text": text,
            "links": [],
            "content_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "content_type": content_type,
        }
    result = extract_page(decoded, final_url)
    result["content_type"] = content_type
    return result
