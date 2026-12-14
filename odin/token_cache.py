"""Chunked, provenance-bound disk caches for ODIN BPE token streams."""

import argparse
from array import array
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

from odin.hashes import sha256_file
from odin.tokenizer import ByteBPETokenizer, load_tokenizer


FORMAT_VERSION = 1
TOKEN_DTYPE = "int32"
TOKEN_BYTE_ORDER = "little"


def tokenizer_fingerprint(tokenizer):
    """Fingerprint the exact tokenizer vocabulary used to create token IDs."""
    payload = json.dumps(tokenizer.to_dict(), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _manifest_path(cache_path):
    return Path(cache_path).with_suffix(Path(cache_path).suffix + ".manifest.json")


def _write_json_atomic(path, payload):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def build_token_cache(source_path, tokenizer, cache_path, chunk_bytes=8 * 1024 * 1024):
    """Encode a text file in bounded byte windows into a memory-mappable int32 cache.

    The encoder reads one chunk plus a look-ahead equal to the largest token's
    byte length minus one. Tokens crossing the nominal chunk boundary are
    committed in full, and the next read begins immediately after those bytes.
    This preserves whole-file BPE output without decoding partial UTF-8 chunks.
    """
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("Disk token caches currently require a ByteBPETokenizer.")
    if isinstance(chunk_bytes, bool) or not isinstance(chunk_bytes, int) or chunk_bytes < 1:
        raise ValueError("chunk_bytes must be a positive integer.")
    if array("I").itemsize != 4 or sys.byteorder != TOKEN_BYTE_ORDER:
        raise RuntimeError("The token cache requires a little-endian platform with 32-bit unsigned integers.")

    source = Path(source_path).resolve()
    destination = Path(cache_path).resolve()
    sidecar = _manifest_path(destination)
    if not source.is_file():
        raise FileNotFoundError(f"Source text file does not exist: {source}")
    if destination == source or sidecar == source:
        raise ValueError("Token cache output and manifest must not overwrite the source text.")
    source_bytes = source.stat().st_size
    if source_bytes == 0:
        raise ValueError("Cannot build a token cache from an empty source file.")

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    source_hash_before = sha256_file(source)
    tokenizer_hash = tokenizer_fingerprint(tokenizer)
    lookahead = max(0, tokenizer.max_token_bytes - 1)
    token_count = 0
    byte_offset = 0

    try:
        with source.open("rb") as input_stream, temporary.open("wb") as output_stream:
            while byte_offset < source_bytes:
                target_bytes = min(chunk_bytes, source_bytes - byte_offset)
                window_bytes = min(
                    source_bytes - byte_offset,
                    target_bytes + lookahead,
                )
                input_stream.seek(byte_offset)
                window = input_stream.read(window_bytes)
                if len(window) != window_bytes:
                    raise OSError("Source file changed or ended during token-cache encoding.")

                encoded = tokenizer.encode_bytes_compact(window)
                committed = array("I")
                committed_bytes = 0
                for token_id in encoded:
                    committed.append(token_id)
                    committed_bytes += tokenizer.token_byte_length(token_id)
                    if committed_bytes >= target_bytes:
                        break

                if committed_bytes < target_bytes or not committed:
                    raise RuntimeError("BPE encoder did not cover the requested source-byte range.")
                if committed_bytes > len(window):
                    raise RuntimeError("BPE encoder returned token lengths beyond the input window.")

                output_stream.write(committed.tobytes())
                token_count += len(committed)
                byte_offset += committed_bytes

            output_stream.flush()
            os.fsync(output_stream.fileno())

        source_hash_after = sha256_file(source)
        if source_hash_after != source_hash_before or source.stat().st_size != source_bytes:
            raise RuntimeError("Source text changed during token-cache creation; cache was discarded.")

        cache_bytes = temporary.stat().st_size
        if cache_bytes != token_count * 4:
            raise RuntimeError("Token-cache byte count does not match the number of int32 token IDs.")
        cache_hash = sha256_file(temporary)

        metadata = {
            "format_version": FORMAT_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "encoder": "byte_bpe_chunked_v1",
            "source_path": str(source),
            "source_sha256": source_hash_before,
            "source_bytes": source_bytes,
            "tokenizer_sha256": tokenizer_hash,
            "tokenizer_vocab_size": tokenizer.vocab_size,
            "max_token_bytes": tokenizer.max_token_bytes,
            "chunk_bytes": chunk_bytes,
            "lookahead_bytes": lookahead,
            "token_dtype": TOKEN_DTYPE,
            "byte_order": TOKEN_BYTE_ORDER,
            "token_count": token_count,
            "cache_bytes": cache_bytes,
            "cache_sha256": cache_hash,
            "limitations": [
                "The cache is valid only for the exact source bytes and tokenizer fingerprint recorded here.",
                "The source file is read in bounded windows; each BPE window includes enough look-ahead for the tokenizer's maximum token byte length.",
                "A matching hash proves cache integrity relative to this manifest, not source licence or training permission.",
            ],
        }
        temporary.replace(destination)
        _write_json_atomic(sidecar, metadata)
        metadata["cache_path"] = str(destination)
        metadata["manifest_path"] = str(sidecar)
        metadata["manifest_sha256"] = sha256_file(sidecar)
        return metadata
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def load_token_cache(cache_path, source_path, tokenizer):
    """Validate a token cache and memory-map its compact int32 token IDs."""
    if not isinstance(tokenizer, ByteBPETokenizer):
        raise TypeError("Disk token caches currently require a ByteBPETokenizer.")
    cache = Path(cache_path).resolve()
    source = Path(source_path).resolve()
    sidecar = _manifest_path(cache)
    if not cache.is_file():
        raise FileNotFoundError(f"Token cache does not exist: {cache}")
    if not source.is_file():
        raise FileNotFoundError(f"Source text file does not exist: {source}")
    if not sidecar.is_file():
        raise FileNotFoundError(f"Token-cache manifest does not exist: {sidecar}")

    try:
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError(f"Invalid token-cache manifest: {error}") from error
    if not isinstance(metadata, dict) or metadata.get("format_version") != FORMAT_VERSION:
        raise ValueError("Unsupported or malformed token-cache manifest.")
    if metadata.get("token_dtype") != TOKEN_DTYPE or metadata.get("byte_order") != TOKEN_BYTE_ORDER:
        raise ValueError("Token-cache dtype or byte order is unsupported.")
    if metadata.get("source_bytes") != source.stat().st_size:
        raise ValueError("Source text byte count does not match the token-cache manifest.")
    if metadata.get("source_sha256") != sha256_file(source):
        raise ValueError("Source text does not match the token cache's source fingerprint.")
    if metadata.get("tokenizer_vocab_size") != tokenizer.vocab_size:
        raise ValueError("Tokenizer vocabulary size does not match the token-cache manifest.")
    if metadata.get("tokenizer_sha256") != tokenizer_fingerprint(tokenizer):
        raise ValueError("Tokenizer does not match the token cache's vocabulary fingerprint.")

    token_count = metadata.get("token_count")
    cache_bytes = cache.stat().st_size
    if isinstance(token_count, bool) or not isinstance(token_count, int) or token_count < 1:
        raise ValueError("Token-cache manifest has an invalid token_count.")
    if metadata.get("cache_bytes") != cache_bytes or cache_bytes != token_count * 4:
        raise ValueError("Token-cache file size does not match its manifest.")
    cache_hash = sha256_file(cache)
    if metadata.get("cache_sha256") != cache_hash:
        raise ValueError("Token-cache SHA-256 does not match its manifest.")

    tokens = torch.from_file(
        str(cache),
        shared=False,
        size=token_count,
        dtype=torch.int32,
    )
    return tokens, {
        "token_cache_path": str(cache),
        "token_cache_manifest_path": str(sidecar),
        "token_cache_manifest_sha256": sha256_file(sidecar),
        "token_cache_sha256": cache_hash,
        "token_cache_tokens": token_count,
        "token_cache_bytes": cache_bytes,
        "token_cache_storage_mode": "memory_mapped_int32",
        "source_sha256": metadata["source_sha256"],
        "tokenizer_sha256": metadata["tokenizer_sha256"],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Build a chunked, memory-mappable token cache for an ODIN BPE tokenizer."
    )
    parser.add_argument("--data", required=True, help="Source UTF-8 corpus file.")
    parser.add_argument("--tokenizer", required=True, help="Trained ODIN BPE tokenizer JSON.")
    parser.add_argument("--output", required=True, help="Output binary token-cache path.")
    parser.add_argument(
        "--chunk-bytes",
        type=int,
        default=8 * 1024 * 1024,
        help="Nominal source-byte window size; BPE look-ahead is added automatically.",
    )
    args = parser.parse_args()

    try:
        tokenizer = load_tokenizer(args.tokenizer)
        metadata = build_token_cache(
            args.data,
            tokenizer,
            args.output,
            chunk_bytes=args.chunk_bytes,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))

    print(f"Token cache written: {metadata['cache_path']}")
    print(f"Source bytes: {metadata['source_bytes']:,}")
    print(f"Tokens: {metadata['token_count']:,} (int32, memory-mappable)")
    print(f"Cache bytes: {metadata['cache_bytes']:,}")
    print(f"Source SHA-256: {metadata['source_sha256']}")
    print(f"Tokenizer SHA-256: {metadata['tokenizer_sha256']}")
    print(f"Cache SHA-256: {metadata['cache_sha256']}")
    print(f"Manifest: {metadata['manifest_path']}")


if __name__ == "__main__":
    main()
