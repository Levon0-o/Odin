import json
import sys
from pathlib import Path


def main():
    destination = Path(sys.argv[1] if len(sys.argv) > 1 else "build")
    root = destination / "corpus-raw"
    root.mkdir(parents=True, exist_ok=True)
    (root / "alpha.txt").write_text(
        "Alpha corpus fixture contains sufficiently varied text for the audit. " * 8,
        encoding="utf-8",
    )
    (root / "beta.txt").write_text(
        "Beta fixture uses distinct content to verify that different documents "
        "remain separate during corpus assembly. " * 8,
        encoding="utf-8",
    )
    (root / "alpha-copy.txt").write_text(
        (root / "alpha.txt").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    manifest = destination / "corpus-sources.json"
    manifest.write_text(json.dumps({
        "sources": [
            {"path": "alpha.txt", "title": "Alpha", "source": "CI fixture", "license": "CC0-1.0", "use_allowed": True},
            {"path": "beta.txt", "title": "Beta", "source": "CI fixture", "license": "CC0-1.0", "use_allowed": True},
            {"path": "alpha-copy.txt", "title": "Alpha copy", "source": "CI fixture", "license": "CC0-1.0", "use_allowed": True},
        ]
    }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
