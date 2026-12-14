import json
from pathlib import Path


def append_metric(path, record):
    """Append one structured metric record to a JSON Lines experiment log."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")
        stream.flush()
