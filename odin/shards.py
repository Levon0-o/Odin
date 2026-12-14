"""Create deterministic, memory-mappable token shards from a corpus provenance manifest."""

import argparse
import array
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from odin.corpus import normalize_document
from odin.hashes import sha256_file
from odin.sharded_data import tokenizer_fingerprint
from odin.tokenizer import ByteBPETokenizer, ByteTokenizer, load_tokenizer


def _safe_source_path(root, relative_path):
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Every source record must have a non-empty relative path.")
    candidate = (root / relative_path).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Source path escapes the source root: {relative_path}") from error
    if candidate == root or not candidate.is_file():
        raise FileNotFoundError(f"Source file does not exist: {candidate}")
    return candidate


class _ShardWriter:
    def __init__(self, output_dir, split, typecode, max_shard_tokens, minimum_tokens):
        self.output_dir = output_dir
        self.split = split
        self.typecode = typecode
        self.max_shard_tokens = max_shard_tokens
        self.minimum_tokens = minimum_tokens
        self.buffer = array.array(typecode)
        self.records = []
        self.total_tokens = 0

    def add(self, tokens):
        if tokens:
            self.buffer.extend(tokens)
        # Keep at least one full training window in the final remainder. This
        # prevents creation of a tiny trailing shard that cannot be sampled.
        while len(self.buffer) >= self.max_shard_tokens + self.minimum_tokens:
            self._emit(self.max_shard_tokens)

    def _emit(self, count):
        if count <= 0 or count > len(self.buffer):
            raise ValueError("Invalid token shard flush size.")
        index = len(self.records)
        filename = f"{self.split}-{index:05d}.tok"
        destination = self.output_dir / filename
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        chunk = self.buffer[:count]
        try:
            with temporary.open("wb") as stream:
                chunk.tofile(stream)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(destination)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        digest = sha256_file(destination)
        self.records.append({
            "split": self.split,
            "path": filename,
            "token_count": count,
            "bytes": destination.stat().st_size,
            "sha256": digest,
        })
        self.total_tokens += count
        del self.buffer[:count]

    def finish(self):
        if len(self.buffer) < self.minimum_tokens:
            raise ValueError(
                f"{self.split} split has only {len(self.buffer)} remaining tokens; "
                f"at least {self.minimum_tokens} are required for a training window."
            )
        self._emit(len(self.buffer))
        self.buffer = array.array(self.typecode)
        return self.records


def select_document_split(documents, validation_fraction):
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one.")
    if len(documents) < 2:
        raise ValueError(
            "Sharded training needs at least two unique source documents so validation "
            "can be held out by document."
        )
    sizes = []
    for index, record in enumerate(documents):
        if not isinstance(record, dict):
            raise ValueError(f"Source document record {index} must be an object.")
        size = record.get("bytes")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise ValueError(f"Source document {index} has an invalid byte count.")
        sizes.append(size)
    target_validation_bytes = max(1, round(sum(sizes) * validation_fraction))
    split_index = len(documents)
    validation_bytes = 0
    while split_index > 1 and validation_bytes < target_validation_bytes:
        split_index -= 1
        validation_bytes += sizes[split_index]
    return split_index, validation_bytes


def build_token_shards(
    provenance_path,
    source_root,
    tokenizer_path,
    output_dir,
    *,
    validation_fraction=0.1,
    max_shard_tokens=1_000_000,
    context_length=128,
):
    """Build train/validation token shards without loading the complete corpus.

    Validation is separated at source-document boundaries using the final
    documents in the corpus builder's stable manifest order. Each document is
    tokenized independently, so no BPE merge can cross a source-document
    boundary. Shards are written atomically and hashed before the manifest is
    published.
    """
    if context_length < 1:
        raise ValueError("context_length must be at least one.")
    minimum_tokens = context_length + 1
    if max_shard_tokens < minimum_tokens:
        raise ValueError("max_shard_tokens must be at least context_length + 1.")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one.")

    provenance_file = Path(provenance_path).resolve()
    root = Path(source_root).resolve()
    destination = Path(output_dir).resolve()
    if not provenance_file.is_file():
        raise FileNotFoundError(f"Corpus provenance file does not exist: {provenance_file}")
    if not root.is_dir():
        raise FileNotFoundError(f"Source root does not exist: {root}")

    try:
        provenance = json.loads(provenance_file.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid corpus provenance manifest: {error}") from error
    if not isinstance(provenance, dict) or provenance.get("format_version") != 1:
        raise ValueError("Unsupported corpus provenance manifest format.")
    documents = provenance.get("documents")
    if not isinstance(documents, list) or not documents:
        raise ValueError("Corpus provenance must include a non-empty documents list.")

    tokenizer = load_tokenizer(tokenizer_path)
    fingerprint = tokenizer_fingerprint(tokenizer)
    provenance_sha256 = sha256_file(provenance_file)
    if isinstance(tokenizer, ByteBPETokenizer):
        tokenizer_metadata = tokenizer.metadata
        if tokenizer_metadata.get("training_split_policy") != "final_documents_by_manifest_order":
            raise ValueError(
                "BPE tokenizers for sharded training must be fitted with "
                "--provenance and --root so validation documents are excluded."
            )
        if tokenizer_metadata.get("source_provenance_sha256") != provenance_sha256:
            raise ValueError(
                "BPE tokenizer was fitted from a different corpus provenance manifest."
            )
        fitted_documents = tokenizer_metadata.get("training_document_paths")
        split_at = select_document_split(documents, validation_fraction)[0]
        train_paths = {record["path"] for record in documents[:split_at]}
        validation_paths = {record["path"] for record in documents[split_at:]}
        if (
            not isinstance(fitted_documents, list)
            or not fitted_documents
            or any(not isinstance(path, str) or not path for path in fitted_documents)
        ):
            raise ValueError("BPE tokenizer metadata must list its training source documents.")
        fitted_paths = set(fitted_documents)
        if not fitted_paths.issubset(train_paths) or fitted_paths.intersection(validation_paths):
            raise ValueError("BPE tokenizer was fitted using documents outside the training split.")
    if isinstance(tokenizer, ByteTokenizer):
        typecode, storage_dtype = "B", "uint8"
    else:
        typecode, storage_dtype = "I", "int32"
    if array.array(typecode).itemsize != (1 if typecode == "B" else 4):
        raise RuntimeError("This platform does not provide the required token storage width.")

    split_index, validation_source_bytes = select_document_split(
        documents, validation_fraction
    )
    train_documents = documents[:split_index]
    validation_documents = documents[split_index:]

    destination.mkdir(parents=True, exist_ok=True)
    writers = {
        "train": _ShardWriter(
            destination, "train", typecode, max_shard_tokens, minimum_tokens
        ),
        "validation": _ShardWriter(
            destination, "validation", typecode, max_shard_tokens, minimum_tokens
        ),
    }
    for split, split_documents in (
        ("train", train_documents),
        ("validation", validation_documents),
    ):
        writer = writers[split]
        for index, record in enumerate(split_documents):
            if not isinstance(record, dict):
                raise ValueError(f"{split} source record {index} must be an object.")
            relative_path = record.get("path")
            source_path = _safe_source_path(root, relative_path)
            text = normalize_document(source_path.read_text(encoding="utf-8"))
            if not text:
                raise ValueError(f"Source document is empty after normalization: {relative_path}")
            encoded = text.encode("utf-8")
            digest = hashlib.sha256(encoded).hexdigest()
            if record.get("sha256") != digest:
                raise ValueError(f"Source document changed since corpus build: {relative_path}")
            if record.get("bytes") != len(encoded) or record.get("characters") != len(text):
                raise ValueError(f"Source document size changed since corpus build: {relative_path}")

            if index:
                writer.add(tokenizer.encode_compact("\n\n"))
            tokens = tokenizer.encode_compact(text)
            if not tokens:
                raise ValueError(f"Source document produced no tokens: {relative_path}")
            writer.add(tokens)

    shard_records = writers["train"].finish() + writers["validation"].finish()
    summary = {
        "source_corpus_bytes": int(provenance.get("output_bytes", 0)),
        "train_documents": len(train_documents),
        "validation_documents": len(validation_documents),
        "train_source_bytes": sum(int(item["bytes"]) for item in train_documents),
        "validation_source_bytes": validation_source_bytes,
        "train_tokens": writers["train"].total_tokens,
        "validation_tokens": writers["validation"].total_tokens,
        "total_tokens": writers["train"].total_tokens + writers["validation"].total_tokens,
        "train_shards": sum(1 for item in shard_records if item["split"] == "train"),
        "validation_shards": sum(1 for item in shard_records if item["split"] == "validation"),
    }
    manifest = {
        "format": "odin_token_shards",
        "format_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_provenance_path": str(provenance_file),
        "source_provenance_sha256": provenance_sha256,
        "source_corpus_sha256": provenance.get("output_sha256"),
        "tokenizer_training_split_policy": (
            tokenizer.metadata.get("training_split_policy")
            if isinstance(tokenizer, ByteBPETokenizer) else "not_applicable_byte_tokenizer"
        ),
        "tokenizer_sha256": fingerprint,
        "tokenizer_type": tokenizer.to_dict().get("type"),
        "vocab_size": tokenizer.vocab_size,
        "storage_dtype": storage_dtype,
        "byteorder": sys.byteorder,
        "context_length": context_length,
        "validation_fraction": validation_fraction,
        "split_policy": "final_documents_by_manifest_order",
        "tokenization_policy": "documents_encoded_independently_with_newline_separator",
        "summary": summary,
        "train_documents": [item["path"] for item in train_documents],
        "validation_documents": [item["path"] for item in validation_documents],
        "shards": shard_records,
        "limitations": [
            "The original source corpus and source documents must remain available for provenance audits.",
            "Document-level holdout prevents exact source-document leakage but not semantic overlap between distinct documents.",
            "Each source document is tokenized independently; BPE merges do not cross document boundaries.",
            "Licence and permitted-use declarations are user supplied and are not independently verified.",
        ],
    }
    manifest_path = destination / "manifest.json"
    temporary_manifest = manifest_path.with_suffix(".json.tmp")
    temporary_manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_manifest.replace(manifest_path)
    return manifest


def main():
    parser = argparse.ArgumentParser(
        description="Build deterministic, memory-mapped ODIN token shards from a corpus provenance manifest."
    )
    parser.add_argument("--provenance", default="data/corpus.txt.manifest.json")
    parser.add_argument("--root", default="data/raw")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer.json")
    parser.add_argument("--output-dir", default="data/token-shards")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--max-shard-tokens", type=int, default=1_000_000)
    parser.add_argument("--context-length", type=int, default=128)
    args = parser.parse_args()
    try:
        manifest = build_token_shards(
            args.provenance,
            args.root,
            args.tokenizer,
            args.output_dir,
            validation_fraction=args.validation_fraction,
            max_shard_tokens=args.max_shard_tokens,
            context_length=args.context_length,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    summary = manifest["summary"]
    print(f"Token shards written: {Path(args.output_dir).resolve() / 'manifest.json'}")
    print(f"Tokenizer: {manifest['tokenizer_type']} ({manifest['vocab_size']} tokens)")
    print(
        f"Documents: {summary['train_documents']} train / "
        f"{summary['validation_documents']} validation"
    )
    print(
        f"Tokens: {summary['train_tokens']:,} train / "
        f"{summary['validation_tokens']:,} validation"
    )
    print(
        f"Shards: {summary['train_shards']} train / "
        f"{summary['validation_shards']} validation"
    )
    print("Shard files are memory-mapped at training time; only sampled batches are copied to the device.")


if __name__ == "__main__":
    main()
