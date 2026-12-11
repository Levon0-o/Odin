import argparse
import hashlib
import json
import unicodedata
from datetime import datetime, timezone
from pathlib import Path


def normalize_document(text):
    """Normalize line endings and Unicode without rewriting paragraph structure."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text.strip()


def _write_text_atomic(path, content):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="\n")
    temporary.replace(destination)


def _write_corpus_atomic(destination, root, documents):
    """Stream unique source documents into the corpus without joining all text in RAM."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    digest = hashlib.sha256()
    output_bytes = 0

    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for index, document in enumerate(documents):
            if index:
                separator = "\n\n"
                stream.write(separator)
                encoded_separator = separator.encode("utf-8")
                digest.update(encoded_separator)
                output_bytes += len(encoded_separator)

            source_path = (root / document["path"]).resolve()
            normalized = normalize_document(source_path.read_text(encoding="utf-8"))
            encoded = normalized.encode("utf-8")
            stream.write(normalized)
            digest.update(encoded)
            output_bytes += len(encoded)

        stream.write("\n")
        digest.update(b"\n")
        output_bytes += 1

    temporary.replace(destination)
    return digest.hexdigest(), output_bytes


def build_corpus(source_root, source_manifest, output_path):
    """Build a deduplicated text corpus from explicitly declared permitted sources."""
    root = Path(source_root).resolve()
    manifest_label = str(source_manifest)
    output_label = str(output_path)
    manifest_path = Path(source_manifest).resolve()
    destination = Path(output_path).resolve()

    if not root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {root}")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Source manifest does not exist: {manifest_path}")

    manifest_bytes = manifest_path.read_bytes()
    declared = json.loads(manifest_bytes.decode("utf-8"))
    source_entries = declared.get("sources")
    if not isinstance(source_entries, list) or not source_entries:
        raise ValueError("Source manifest must contain a non-empty 'sources' list.")

    documents = []
    duplicates = []
    seen_hashes = {}

    for index, entry in enumerate(source_entries):
        if not isinstance(entry, dict):
            raise ValueError(f"Source entry {index} must be an object.")
        for field in ("path", "title", "source", "license"):
            if not isinstance(entry.get(field), str) or not entry[field].strip():
                raise ValueError(f"Source entry {index} requires a non-empty '{field}'.")
        if entry.get("use_allowed") is not True:
            raise ValueError(
                f"Source entry {index} ({entry['path']}) must explicitly set "
                "'use_allowed' to true after its licence and terms have been checked."
            )

        source_path = (root / entry["path"]).resolve()
        if not source_path.is_relative_to(root):
            raise ValueError(f"Source path escapes the source directory: {entry['path']}")
        if not source_path.is_file():
            raise FileNotFoundError(f"Source file does not exist: {source_path}")

        normalized = normalize_document(source_path.read_text(encoding="utf-8"))
        if not normalized:
            raise ValueError(f"Source file is empty after normalization: {entry['path']}")

        content_bytes = normalized.encode("utf-8")
        digest = hashlib.sha256(content_bytes).hexdigest()
        if digest in seen_hashes:
            duplicates.append({
                "path": entry["path"],
                "title": entry["title"].strip(),
                "source": entry["source"].strip(),
                "license": entry["license"].strip(),
                "use_allowed": True,
                "duplicate_of": seen_hashes[digest],
                "sha256": digest,
            })
            continue

        seen_hashes[digest] = entry["path"]
        documents.append({
            "path": entry["path"],
            "title": entry["title"].strip(),
            "source": entry["source"].strip(),
            "license": entry["license"].strip(),
            "sha256": digest,
            "bytes": len(content_bytes),
            "characters": len(normalized),
            "use_allowed": True,
        })

    if not documents:
        raise ValueError("No unique documents were available to build the corpus.")

    output_hash, output_bytes = _write_corpus_atomic(destination, root, documents)
    metadata = {
        "format_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_manifest": manifest_label,
        "source_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "output_path": output_label,
        "output_sha256": output_hash,
        "output_bytes": output_bytes,
        "document_count": len(documents),
        "duplicate_count": len(duplicates),
        "documents": documents,
        "duplicates": duplicates,
        "notice": (
            "Licence and permitted-use declarations are user supplied and are not "
            "independently verified by ODIN."
        ),
    }

    sidecar = destination.with_suffix(destination.suffix + ".manifest.json")
    _write_text_atomic(sidecar, json.dumps(metadata, ensure_ascii=False, indent=2))
    return metadata


def main():
    parser = argparse.ArgumentParser(
        description="Build a deduplicated ODIN training corpus with source metadata."
    )
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--manifest", default="data/sources.json")
    parser.add_argument("--output", default="data/corpus.txt")
    args = parser.parse_args()

    try:
        metadata = build_corpus(args.root, args.manifest, args.output)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))

    print(f"Corpus written: {metadata['output_path']}")
    print(f"Unique documents: {metadata['document_count']}")
    print(f"Duplicates skipped: {metadata['duplicate_count']}")
    print(f"UTF-8 bytes: {metadata['output_bytes']}")
    print(f"SHA-256: {metadata['output_sha256']}")
    print("Source licences are recorded but must be verified by the dataset maintainer.")


if __name__ == "__main__":
    main()
