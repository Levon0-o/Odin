"""Integrity and quality checks for ODIN pretraining corpora.

The auditor verifies the built corpus against its provenance sidecar and, when
available, the original source files and source manifest. Quality heuristics
are warnings only: they identify material worth reviewing, not licensing or
semantic defects that ODIN can independently prove.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from odin.corpus import normalize_document
from odin.hashes import sha256_file


def _safe_source_path(root, relative_path):
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Every provenance record must contain a non-empty source path.")
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Source path escapes the corpus root: {relative_path}") from error
    if candidate == root or not candidate.is_file():
        raise ValueError(f"Source file does not exist: {relative_path}")
    return candidate


def _document_metrics(text):
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    repeated_line_fraction = (
        (len(lines) - len(set(lines))) / len(lines) if len(lines) >= 5 else 0.0
    )
    control_characters = sum(
        1 for character in text
        if ord(character) < 32 and character not in "\n\r\t"
    )
    return {
        "characters": len(text),
        "words": len(text.split()),
        "non_empty_lines": len(lines),
        "unique_non_empty_lines": len(set(lines)),
        "repeated_line_fraction": repeated_line_fraction,
        "replacement_characters": text.count("\ufffd"),
        "control_characters": control_characters,
    }


def audit_corpus(
    corpus_path,
    source_root,
    provenance_path=None,
    *,
    source_manifest=None,
    min_document_characters=200,
    max_repeated_line_fraction=0.5,
):
    """Return a deterministic integrity report for a built corpus.

    Raises ValueError for invalid audit configuration or malformed metadata.
    Integrity mismatches are returned as report errors so the CLI can emit a
    complete report rather than stopping at the first discrepancy.
    """
    if min_document_characters < 0:
        raise ValueError("min_document_characters must be non-negative.")
    if not 0.0 <= max_repeated_line_fraction <= 1.0:
        raise ValueError("max_repeated_line_fraction must be between zero and one.")

    corpus = Path(corpus_path).resolve()
    root = Path(source_root).resolve()
    sidecar = (
        Path(provenance_path).resolve()
        if provenance_path is not None
        else corpus.with_suffix(corpus.suffix + ".manifest.json")
    )
    if not corpus.is_file():
        raise FileNotFoundError(f"Corpus file does not exist: {corpus}")
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory does not exist: {root}")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Corpus provenance sidecar does not exist: {sidecar}")

    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid corpus provenance JSON: {error}") from error
    if not isinstance(metadata, dict):
        raise ValueError("Corpus provenance sidecar must contain a JSON object.")

    documents = metadata.get("documents")
    duplicates = metadata.get("duplicates", [])
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus provenance must contain a non-empty documents list.")
    if not isinstance(duplicates, list):
        raise ValueError("Corpus provenance duplicates field must be a list.")
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported corpus provenance format_version.")

    errors = []
    warnings = []
    document_reports = []
    seen_hashes = {}
    seen_paths = set()
    seen_duplicate_paths = set()
    reconstructed = hashlib.sha256()
    reconstructed_bytes = 0
    total_characters = 0
    total_words = 0
    documents_read = 0

    def add_error(code, message, path=None):
        item = {"code": code, "message": message}
        if path is not None:
            item["path"] = path
        errors.append(item)

    def add_warning(code, message, path=None):
        item = {"code": code, "message": message}
        if path is not None:
            item["path"] = path
        warnings.append(item)

    if metadata.get("document_count") != len(documents):
        add_error("document_count_mismatch", "The sidecar document_count does not match its documents list.")
    if metadata.get("duplicate_count") != len(duplicates):
        add_error("duplicate_count_mismatch", "The sidecar duplicate_count does not match its duplicates list.")

    for index, record in enumerate(documents):
        if not isinstance(record, dict):
            add_error("invalid_document_record", f"Document record {index} is not an object.")
            continue
        relative_path = record.get("path")
        try:
            source_path = _safe_source_path(root, relative_path)
            text = normalize_document(source_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as error:
            add_error("source_unreadable", str(error), relative_path if isinstance(relative_path, str) else None)
            continue

        documents_read += 1
        if relative_path in seen_paths:
            add_error("duplicate_document_path", "A source path appears more than once in the unique documents list.", relative_path)
        seen_paths.add(relative_path)

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if record.get("sha256") != digest:
            add_error("source_hash_mismatch", "The source file no longer matches the SHA-256 recorded at corpus build time.", relative_path)
        if record.get("bytes") != len(text.encode("utf-8")):
            add_error("source_byte_count_mismatch", "The normalized source byte count differs from the sidecar.", relative_path)
        if record.get("characters") != len(text):
            add_error("source_character_count_mismatch", "The normalized source character count differs from the sidecar.", relative_path)
        if digest in seen_hashes:
            add_error(
                "undetected_duplicate",
                f"This document duplicates {seen_hashes[digest]!r} but is listed as unique.",
                relative_path,
            )
        else:
            seen_hashes[digest] = relative_path

        if index:
            separator = b"\n\n"
            reconstructed.update(separator)
            reconstructed_bytes += len(separator)
        encoded = text.encode("utf-8")
        reconstructed.update(encoded)
        reconstructed_bytes += len(encoded)

        metrics = _document_metrics(text)
        total_characters += metrics["characters"]
        total_words += metrics["words"]
        document_reports.append({"path": relative_path, "sha256": digest, **metrics})

        if metrics["characters"] < min_document_characters:
            add_warning(
                "short_document",
                f"Document contains {metrics['characters']} characters; review whether it adds useful training signal.",
                relative_path,
            )
        if (
            metrics["non_empty_lines"] >= 5
            and metrics["repeated_line_fraction"] > max_repeated_line_fraction
        ):
            add_warning(
                "repeated_lines",
                f"{metrics['repeated_line_fraction']:.1%} of non-empty lines are repeats; inspect for boilerplate or extraction loops.",
                relative_path,
            )
        if metrics["replacement_characters"]:
            add_warning(
                "unicode_replacement_characters",
                f"Document contains {metrics['replacement_characters']} Unicode replacement characters.",
                relative_path,
            )
        if metrics["control_characters"]:
            add_warning(
                "control_characters",
                f"Document contains {metrics['control_characters']} unexpected control characters.",
                relative_path,
            )

    for index, record in enumerate(duplicates):
        if not isinstance(record, dict):
            add_error("invalid_duplicate_record", f"Duplicate record {index} is not an object.")
            continue
        relative_path = record.get("path")
        canonical_path = record.get("duplicate_of")
        try:
            duplicate_path = _safe_source_path(root, relative_path)
            duplicate_text = normalize_document(duplicate_path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, ValueError) as error:
            add_error("duplicate_source_unreadable", str(error), relative_path if isinstance(relative_path, str) else None)
            continue

        if relative_path in seen_paths:
            add_error("duplicate_path_is_unique", "A duplicate record reuses a path already listed as a unique document.", relative_path)
        if relative_path in seen_duplicate_paths:
            add_error("duplicate_path_reused", "A source path appears more than once in the duplicates list.", relative_path)
        seen_duplicate_paths.add(relative_path)

        duplicate_hash = hashlib.sha256(duplicate_text.encode("utf-8")).hexdigest()
        if record.get("sha256") != duplicate_hash:
            add_error("duplicate_hash_mismatch", "Duplicate source no longer matches its recorded SHA-256.", relative_path)
        if not isinstance(canonical_path, str) or not canonical_path.strip():
            add_error("invalid_duplicate_target", "duplicate_of must be a non-empty source path.", relative_path)
        elif canonical_path not in seen_paths:
            add_error("unknown_duplicate_target", "duplicate_of does not identify a unique source document.", relative_path)
        elif seen_hashes.get(duplicate_hash) != canonical_path:
            add_error("duplicate_relationship_mismatch", "The duplicate source no longer matches its declared canonical source.", relative_path)

    corpus_hash = sha256_file(corpus)
    corpus_bytes = corpus.stat().st_size
    if metadata.get("output_sha256") != corpus_hash:
        add_error("corpus_hash_mismatch", "The corpus file does not match output_sha256 in its provenance sidecar.")
    if metadata.get("output_bytes") != corpus_bytes:
        add_error("corpus_byte_count_mismatch", "The corpus byte count differs from the provenance sidecar.")

    if documents_read == len(documents):
        reconstructed.update(b"\n")
        reconstructed_bytes += 1
        if reconstructed.hexdigest() != corpus_hash or reconstructed_bytes != corpus_bytes:
            add_error(
                "corpus_reconstruction_mismatch",
                "The corpus cannot be reproduced from the current source files and provenance ordering.",
            )

    source_manifest_hash = None
    if source_manifest is not None:
        source_manifest_path = Path(source_manifest).resolve()
        if not source_manifest_path.is_file():
            add_error("source_manifest_missing", f"Original source manifest does not exist: {source_manifest_path}")
        else:
            source_manifest_hash = sha256_file(source_manifest_path)
            if metadata.get("source_manifest_sha256") != source_manifest_hash:
                add_error(
                    "source_manifest_hash_mismatch",
                    "The original source manifest differs from the version used to build this corpus.",
                )

    status = "failed" if errors else "warning" if warnings else "passed"
    return {
        "format_version": 1,
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "corpus": str(corpus),
        "corpus_sha256": corpus_hash,
        "corpus_bytes": corpus_bytes,
        "source_root": str(root),
        "provenance_sidecar": str(sidecar),
        "source_manifest_sha256": source_manifest_hash,
        "summary": {
            "unique_documents": len(documents),
            "duplicate_documents": len(duplicates),
            "documents_read": documents_read,
            "characters": total_characters,
            "words": total_words,
            "errors": len(errors),
            "warnings": len(warnings),
        },
        "documents": document_reports,
        "errors": errors,
        "warnings": warnings,
        "limitations": [
            "Integrity checks prove consistency with the supplied manifests, not ownership or licence validity.",
            "Quality heuristics are language-agnostic signals for manual review; they do not measure factual accuracy, usefulness, or model capability.",
            "A clean audit does not prove that training and evaluation datasets are free of semantic overlap.",
        ],
    }


def _write_json_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(
        description="Verify an ODIN corpus against source files and its provenance metadata."
    )
    parser.add_argument("--corpus", default="data/corpus.txt")
    parser.add_argument("--root", default="data/raw", help="Root containing the original source files.")
    parser.add_argument("--provenance", help="Corpus sidecar; defaults to <corpus>.manifest.json.")
    parser.add_argument("--source-manifest", help="Optional original sources.json to verify its build-time hash.")
    parser.add_argument("--report", help="Optional path for a machine-readable JSON audit report.")
    parser.add_argument("--min-document-characters", type=int, default=200)
    parser.add_argument("--max-repeated-line-fraction", type=float, default=0.5)
    parser.add_argument("--fail-on-warnings", action="store_true")
    args = parser.parse_args()

    try:
        report = audit_corpus(
            args.corpus,
            args.root,
            args.provenance,
            source_manifest=args.source_manifest,
            min_document_characters=args.min_document_characters,
            max_repeated_line_fraction=args.max_repeated_line_fraction,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))

    if args.report:
        _write_json_atomic(args.report, report)
        print(f"Audit report: {args.report}")
    summary = report["summary"]
    print(f"Corpus audit: {report['status'].upper()}")
    print(
        f"Documents: {summary['unique_documents']} unique, "
        f"{summary['duplicate_documents']} duplicates; "
        f"{summary['characters']:,} characters, {summary['words']:,} words"
    )
    print(f"Integrity errors: {summary['errors']}; quality warnings: {summary['warnings']}")
    for issue in report["errors"]:
        print(f"ERROR [{issue['code']}]: {issue['message']}")
    for issue in report["warnings"]:
        suffix = f" ({issue['path']})" if issue.get("path") else ""
        print(f"WARNING [{issue['code']}]: {issue['message']}{suffix}")

    if report["status"] == "failed" or (args.fail_on_warnings and report["warnings"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
