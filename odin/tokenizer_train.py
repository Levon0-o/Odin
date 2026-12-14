import argparse
import hashlib
import json
from pathlib import Path

from odin.corpus import normalize_document
from odin.hashes import sha256_file
from odin.shards import select_document_split
from odin.tokenizer import ByteBPETokenizer


def _training_text_from_provenance(provenance_path, source_root, validation_fraction, max_training_bytes):
    provenance_file = Path(provenance_path).resolve()
    root = Path(source_root).resolve()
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
        raise ValueError("Corpus provenance must contain a non-empty documents list.")

    split_index, _ = select_document_split(documents, validation_fraction)
    training_documents = documents[:split_index]
    parts = []
    used_paths = []
    byte_count = 0

    for index, record in enumerate(training_documents):
        if not isinstance(record, dict):
            raise ValueError(f"Training source record {index} must be an object.")
        relative_path = record.get("path")
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise ValueError(f"Training source record {index} requires a relative path.")
        source_path = (root / relative_path).resolve()
        try:
            source_path.relative_to(root)
        except ValueError as error:
            raise ValueError(f"Source path escapes the source root: {relative_path}") from error
        if source_path == root or not source_path.is_file():
            raise FileNotFoundError(f"Training source file does not exist: {source_path}")

        text = normalize_document(source_path.read_text(encoding="utf-8"))
        encoded = text.encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()
        if record.get("sha256") != digest:
            raise ValueError(f"Source document changed since corpus build: {relative_path}")
        if record.get("bytes") != len(encoded) or record.get("characters") != len(text):
            raise ValueError(f"Source document size changed since corpus build: {relative_path}")

        separator = "\n\n" if parts else ""
        separator_bytes = len(separator.encode("utf-8"))
        remaining = max_training_bytes - byte_count
        if remaining <= separator_bytes:
            break
        if separator:
            parts.append(separator)
            byte_count += separator_bytes
            remaining -= separator_bytes

        if len(encoded) > remaining:
            # Keep the byte cap while avoiding a truncated UTF-8 code point.
            partial = encoded[:remaining].decode("utf-8", errors="ignore")
            if partial:
                parts.append(partial)
                byte_count += len(partial.encode("utf-8"))
                used_paths.append(relative_path)
            break

        parts.append(text)
        byte_count += len(encoded)
        used_paths.append(relative_path)
        if byte_count >= max_training_bytes:
            break

    training_text = "".join(parts)
    if len(training_text) < 2:
        raise ValueError("Selected training documents contain too little text to fit a tokenizer.")
    return (
        training_text,
        used_paths,
        sha256_file(provenance_file),
        str(provenance_file),
    )


def main():
    parser = argparse.ArgumentParser(
        description="Train ODIN's byte-level BPE tokenizer from permitted training text."
    )
    parser.add_argument("--input", default="data/train.txt")
    parser.add_argument(
        "--provenance",
        help="Use the corpus provenance sidecar and fit only on training-side source documents.",
    )
    parser.add_argument("--root", default="data/raw", help="Source root used with --provenance.")
    parser.add_argument("--output", default="artifacts/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=320)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--max-training-bytes",
        type=int,
        default=1_000_000,
        help="Maximum UTF-8 bytes used to fit BPE when --provenance is supplied.",
    )
    args = parser.parse_args()

    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1.")
    if args.max_training_bytes < 2:
        parser.error("--max-training-bytes must be at least 2.")

    if args.provenance:
        try:
            (
                training_text,
                training_document_paths,
                provenance_sha256,
                provenance_label,
            ) = _training_text_from_provenance(
                args.provenance,
                args.root,
                args.validation_fraction,
                args.max_training_bytes,
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        training_bytes = training_text.encode("utf-8")
        tokenizer_metadata = {
            "source": provenance_label,
            "source_provenance_sha256": provenance_sha256,
            "training_sha256": hashlib.sha256(training_bytes).hexdigest(),
            "training_bytes": len(training_bytes),
            "training_document_paths": training_document_paths,
            "training_split_policy": "final_documents_by_manifest_order",
            "validation_fraction_excluded": args.validation_fraction,
            "max_training_bytes": args.max_training_bytes,
            "algorithm": "greedy_frequency_byte_bpe_v1",
        }
    else:
        source = Path(args.input)
        raw = source.read_bytes()
        text = raw.decode("utf-8")
        if len(text) < 2:
            parser.error("Input text is too short to train a tokenizer.")
        train_chars = max(
            1,
            min(len(text) - 1, int(len(text) * (1.0 - args.validation_fraction))),
        )
        training_text = text[:train_chars]
        training_bytes = training_text.encode("utf-8")
        tokenizer_metadata = {
            "source": str(source),
            "training_sha256": hashlib.sha256(training_bytes).hexdigest(),
            "training_bytes": len(training_bytes),
            "validation_fraction_excluded": args.validation_fraction,
            "algorithm": "greedy_frequency_byte_bpe_v1",
        }

    tokenizer = ByteBPETokenizer.train(
        training_text,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        metadata=tokenizer_metadata,
    )
    tokenizer.save(args.output)
    print(f"Tokenizer saved: {args.output}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Learned merges: {len(tokenizer.merges)}")
    print(f"Tokenizer training bytes: {len(training_bytes):,}")
    if args.provenance:
        print(f"Training documents used: {len(training_document_paths)}")
        print("Validation documents were excluded by source-document boundary.")
    else:
        print("Tokenizer fitted on the training prefix of the supplied text file.")
    print("No pretrained vocabulary or tokenizer was used.")


if __name__ == "__main__":
    main()
