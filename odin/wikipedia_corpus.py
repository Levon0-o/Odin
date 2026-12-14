"""Download a traceable English Wikipedia starter corpus.

Article text is retrieved through the MediaWiki API. The downloader records
page URLs and the CC BY-SA 4.0 license in a source manifest suitable for
ODIN's existing corpus builder. It does not silently mark data as approved:
pass --accept-cc-by-sa-4.0 only after reviewing the license and intended use.
"""
import argparse
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


API_URL = "https://en.wikipedia.org/w/api.php"
LICENSE = "CC BY-SA 4.0"
LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
USER_AGENT = "ODIN-TrainingCorpus/0.1 (https://github.com/Levon0-o/Odin)"
BATCH_SIZE = 1

# A deliberately broad, English-language starter set. These are article
# titles, not a claim that the resulting corpus is sufficient for general AI.
STARTER_ARTICLES = (
    "Artificial intelligence", "Computer", "Computer science",
    "Machine learning", "Deep learning", "Neural network",
    "Transformer (machine learning model)", "Natural language processing",
    "Information theory", "Algorithm", "Data structure",
    "Programming language", "Software engineering", "Operating system",
    "Computer network", "Internet", "World Wide Web", "Database",
    "Cryptography", "Computer security", "Robotics", "Automation",
    "Mathematics", "Arithmetic", "Algebra", "Geometry", "Calculus",
    "Linear algebra", "Statistics", "Probability", "Set theory",
    "Mathematical logic", "Discrete mathematics", "Number theory",
    "Optimization (mathematics)", "Physics", "Classical mechanics",
    "Quantum mechanics", "Thermodynamics", "Electromagnetism",
    "Chemistry", "Chemical reaction", "Molecule", "Atom",
    "Materials science", "Engineering", "Mechanical engineering",
    "Electrical engineering", "Control engineering", "Electronics",
    "Energy", "Renewable energy", "Nuclear power", "Astronomy",
    "Solar System", "Star", "Galaxy", "Earth", "Geology",
    "Atmosphere", "Climate", "Biology", "Cell biology", "Genetics",
    "Evolution", "Ecology", "Microbiology", "Scientific method",
    "Science", "History of science", "Logic", "Philosophy",
    "Epistemology", "Linguistics", "Language", "Writing system",
    "Economics", "Macroeconomics", "Microeconomics", "Geography",
    "Cartography", "World history", "Ancient history",
    "European history", "Industrial Revolution", "Transportation",
    "Automobile", "Internal combustion engine", "Electric vehicle",
    "Aviation", "Aircraft", "Spaceflight", "Computer hardware",
    "Central processing unit", "Graphics processing unit",
    "Random-access memory", "Solid-state drive", "Microprocessor",
    "Numerical analysis", "Scientific computing", "Computer vision",
    "Reinforcement learning", "Artificial neural network",
)


def _slug(title):
    slug = re.sub(r"[^a-z0-9]+", "-", title.casefold()).strip("-")
    return (slug[:72].rstrip("-") or "article")


def _batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _request_batch(titles, opener=None, timeout=45):
    if opener is None:
        opener = urlopen
    query = urlencode({
        "action": "query",
        "format": "json",
        "formatversion": 2,
        "prop": "extracts|info",
        "inprop": "url",
        "explaintext": 1,
        "exlimit": 1,
        "exsectionformat": "plain",
        "redirects": 1,
        "titles": "|".join(titles),
    })
    request = Request(
        f"{API_URL}?{query}",
        headers={
            "User-Agent": USER_AGENT,
            "Accept": "application/json",
        },
    )
    for attempt in range(3):
        try:
            with opener(request, timeout=timeout) as response:
                payload = json.loads(response.read().decode("utf-8"))
            return payload.get("query", {}).get("pages", [])
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise
            retry_after = error.headers.get("Retry-After")
            try:
                delay = min(30.0, max(1.0, float(retry_after)))
            except (TypeError, ValueError):
                delay = 2.0 ** (attempt + 1)
            time.sleep(delay)
    return []


def fetch_pages(titles, request_delay=0.2, opener=None, sleep=None):
    """Fetch article extracts in bounded API batches; skip missing/empty pages."""
    if sleep is None:
        sleep = time.sleep
    results = []
    seen_page_ids = set()
    batches = list(_batches(list(titles), BATCH_SIZE))
    for batch_index, batch in enumerate(batches):
        pages = _request_batch(batch, opener=opener)
        for page in pages:
            if page.get("missing") or page.get("pageid") is None:
                continue
            extract = page.get("extract", "").strip()
            if len(extract) < 500:
                continue
            page_id = int(page["pageid"])
            if page_id in seen_page_ids:
                continue
            seen_page_ids.add(page_id)
            title = page.get("title", "").strip()
            if not title:
                continue
            page_url = page.get("fullurl") or (
                "https://en.wikipedia.org/wiki/" + title.replace(" ", "_")
            )
            results.append({
                "page_id": page_id,
                "revision_id": page.get("lastrevid"),
                "title": title,
                "url": page_url,
                "extract": extract,
            })
        if request_delay and batch_index + 1 < len(batches):
            sleep(request_delay)
    return results


def _write_text(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8", newline="\n")
    temporary.replace(path)


def prepare_corpus(
    output_root="data/raw/wikipedia",
    manifest_path="data/sources.json",
    max_articles=100,
    request_delay=0.2,
    accept_license=False,
    overwrite=False,
    opener=None,
    sleep=None,
):
    """Download article text and produce the source manifest for odin.corpus."""
    if isinstance(max_articles, bool) or not isinstance(max_articles, int):
        raise TypeError("max_articles must be an integer.")
    if not 1 <= max_articles <= len(STARTER_ARTICLES):
        raise ValueError(
            f"max_articles must be between 1 and {len(STARTER_ARTICLES)}."
        )
    if request_delay < 0:
        raise ValueError("request_delay cannot be negative.")

    root = Path(output_root)
    manifest = Path(manifest_path)
    if root.exists() and any(root.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Output directory is not empty: {root}. Use --overwrite to replace it."
        )
    if manifest.exists() and not overwrite:
        raise FileExistsError(
            f"Source manifest already exists: {manifest}. Use --overwrite to replace it."
        )

    pages = fetch_pages(
        STARTER_ARTICLES[:max_articles],
        request_delay=request_delay,
        opener=opener,
        sleep=sleep,
    )
    if not pages:
        raise RuntimeError(
            "Wikipedia returned no usable article extracts. Check the network and retry."
        )

    root.mkdir(parents=True, exist_ok=True)
    retrieved_at = datetime.now(timezone.utc).isoformat()
    sources = []
    attribution_lines = [
        "# ODIN Wikipedia starter corpus attribution",
        "",
        f"Retrieved: {retrieved_at}",
        "",
        "Article text was fetched from the English Wikipedia through its public "
        "MediaWiki API. The text is identified as CC BY-SA 4.0; reuse must comply "
        f"with the [license]({LICENSE_URL}).",
        "",
        "Attribution is provided by linking each article and its revision history. "
        "ODIN stores extracted plain text, removing page formatting; this is a "
        "format conversion, not an endorsement by Wikipedia or its contributors.",
        "",
        "The dataset manifest records the source URL for every document. Review "
        "page-specific notices and the license terms before approving the data "
        "for a training run. ShareAlike obligations may apply to adaptations.",
        "",
        "## Articles",
        "",
    ]

    for index, page in enumerate(pages, start=1):
        filename = f"{index:04d}-{_slug(page['title'])}.txt"
        _write_text(root / filename, page["extract"].strip() + "\n")
        sources.append({
            "path": filename,
            "title": page["title"],
            "source": page["url"],
            "license": LICENSE,
            "use_allowed": bool(accept_license),
        })
        history_url = page["url"] + ("&" if "?" in page["url"] else "?") + "action=history"
        attribution_lines.append(
            f"{index}. [{page['title']}]({page['url']}) — "
            f"[revision history]({history_url})"
        )

    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_payload = {
        "sources": sources,
        "dataset": "English Wikipedia starter articles",
        "license": LICENSE,
        "license_url": LICENSE_URL,
        "retrieved_at": retrieved_at,
        "notice": (
            "Review page-specific notices and applicable license obligations. "
            "use_allowed is true only after explicit acceptance at download time or approval after review."
        ),
    }
    _write_text(
        manifest,
        json.dumps(manifest_payload, ensure_ascii=False, indent=2) + "\n",
    )
    _write_text(root / "ATTRIBUTION.md", "\n".join(attribution_lines) + "\n")
    return {
        "article_count": len(sources),
        "output_root": str(root),
        "manifest_path": str(manifest),
        "use_allowed": bool(accept_license),
    }



def approve_manifest(manifest_path="data/sources.json"):
    """Approve an existing Wikipedia manifest after the user reviews its terms."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Source manifest does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    sources = payload.get("sources")
    if payload.get("license") != LICENSE or not isinstance(sources, list) or not sources:
        raise ValueError("Manifest is not a valid Wikipedia CC BY-SA 4.0 manifest.")
    for source in sources:
        if not isinstance(source, dict) or source.get("license") != LICENSE:
            raise ValueError("Manifest contains a source with an unexpected license.")
        source_url = source.get("source")
        if not isinstance(source_url, str) or not source_url.startswith("https://en.wikipedia.org/"):
            raise ValueError("Manifest contains a source without a valid Wikipedia URL.")
    for source in sources:
        source["use_allowed"] = True
    payload["approval"] = {
        "license": LICENSE,
        "approved_at": datetime.now(timezone.utc).isoformat(),
        "method": "explicit local approval after license and page review",
    }
    _write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    return len(sources)

def main():
    parser = argparse.ArgumentParser(
        description="Download a traceable English Wikipedia starter corpus for ODIN."
    )
    parser.add_argument("--output-root", default="data/raw/wikipedia")
    parser.add_argument("--manifest", default="data/sources.json")
    parser.add_argument("--max-articles", type=int, default=100)
    parser.add_argument("--request-delay", type=float, default=0.2)
    parser.add_argument(
        "--accept-cc-by-sa-4.0",
        dest="accept_cc_by_sa_4_0",
        action="store_true",
        help=(
            "Mark downloaded sources as approved for the corpus builder after "
            "you have reviewed the CC BY-SA 4.0 terms and page notices."
        ),
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--approve-existing",
        action="store_true",
        help="Approve an existing manifest after license review; does not download data.",
    )
    args = parser.parse_args()
    if args.approve_existing:
        try:
            count = approve_manifest(args.manifest)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            parser.error(str(error))
        print(f"Approved {count} sources in {args.manifest}")
        return
    try:
        report = prepare_corpus(
            output_root=args.output_root,
            manifest_path=args.manifest,
            max_articles=args.max_articles,
            request_delay=args.request_delay,
            accept_license=args.accept_cc_by_sa_4_0,
            overwrite=args.overwrite,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(f"Downloaded articles: {report['article_count']}")
    print(f"Source manifest: {report['manifest_path']}")
    print(f"Article files: {report['output_root']}")
    print(f"Approved for corpus build: {report['use_allowed']}")
    if not report["use_allowed"]:
        print("Review licensing, then rerun with --accept-cc-by-sa-4.0 to approve.")


if __name__ == "__main__":
    main()
