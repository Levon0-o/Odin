import json
import sys
from pathlib import Path


def main():
    destination = Path(sys.argv[1] if len(sys.argv) > 1 else "build")
    root = destination / "sharded-raw"
    root.mkdir(parents=True, exist_ok=True)
    records = []
    for index in range(5):
        body = (
            f"Document {index} contains enough unique training text for streaming. "
            f"ODIN sharded corpus fixture section {index}. "
        ) * 80
        filename = f"document-{index}.txt"
        (root / filename).write_text(body, encoding="utf-8")
        records.append({
            "path": filename,
            "title": f"Fixture document {index}",
            "source": "synthetic CI fixture",
            "license": "CC0-1.0",
            "use_allowed": True,
        })
    (destination / "sharded-sources.json").write_text(
        json.dumps({"sources": records}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
