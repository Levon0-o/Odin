"""Reproducible multi-document bits-per-byte evaluation for ODIN."""

import argparse
import bisect
import codecs
import json
import math
from pathlib import Path

import torch

from odin.checkpoint import load_checkpoint
from odin.config import ModelConfig
from odin.core.model import OdinModel
from odin.data import load_token_data
from odin.hashes import sha256_file
from odin.tokenizer import ByteBPETokenizer, ByteTokenizer, tokenizer_from_dict


def _positive_integer(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _resolve_manifest_document(root, relative_path):
    if not isinstance(relative_path, str) or not relative_path.strip():
        raise ValueError("Manifest document path must be a non-empty string.")

    relative = Path(relative_path)
    if relative.is_absolute():
        raise ValueError(f"Manifest document path must be relative: {relative_path}")

    resolved_root = Path(root).resolve()
    resolved_path = (resolved_root / relative).resolve()
    if resolved_path == resolved_root or resolved_root not in resolved_path.parents:
        raise ValueError(f"Manifest document escapes the data root: {relative_path}")
    return resolved_path


def load_evaluation_documents(data_paths=None, manifest_path=None, data_root=None):
    """Load individual evaluation files, optionally verifying a source manifest.

    Returns a list of document dictionaries and dataset-level provenance.
    Manifest records may include sha256 and bytes fields; when present, both
    are verified before any model is loaded.
    """
    data_paths = list(data_paths or [])

    if manifest_path is not None and data_paths:
        raise ValueError("Use either data_paths or manifest_path, not both.")
    if manifest_path is not None and data_root is None:
        raise ValueError("data_root is required when manifest_path is supplied.")
    if manifest_path is None and data_root is not None:
        raise ValueError("data_root requires manifest_path.")

    documents = []
    dataset_info = {
        "manifest_path": None,
        "manifest_sha256": None,
    }

    if manifest_path is not None:
        manifest_file = Path(manifest_path)
        payload = json.loads(manifest_file.read_text(encoding="utf-8"))
        records = payload.get("sources") if isinstance(payload, dict) else None
        if not isinstance(records, list) or not records:
            raise ValueError("Evaluation manifest must contain a non-empty sources list.")

        dataset_info["manifest_path"] = str(manifest_file)
        dataset_info["manifest_sha256"] = sha256_file(manifest_file)

        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise ValueError(f"Manifest source {index} must be an object.")
            path = _resolve_manifest_document(data_root, record.get("path"))
            title = record.get("title") or path.name
            expected_hash = record.get("sha256")
            expected_bytes = record.get("bytes")
            documents.append(
                _load_document(path, title, expected_hash, expected_bytes)
            )
    else:
        if not data_paths:
            raise ValueError("At least one data file or a manifest is required.")
        for item in data_paths:
            path = Path(item).resolve()
            documents.append(_load_document(path, path.stem))

    if not documents:
        raise ValueError("No evaluation documents were supplied.")
    return documents, dataset_info


def _load_document(path, title, expected_hash=None, expected_bytes=None):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation document does not exist: {path}")

    actual_bytes = path.stat().st_size
    actual_hash = sha256_file(path)

    if expected_bytes is not None:
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int):
            raise ValueError(f"Invalid byte count in manifest for {path.name}.")
        if expected_bytes != actual_bytes:
            raise ValueError(f"Evaluation document byte count mismatch: {path}")

    if expected_hash is not None and expected_hash != actual_hash:
        raise ValueError(f"Evaluation document SHA-256 mismatch: {path}")

    # Validate UTF-8 incrementally so large documents do not need a second full copy in memory.
    decoder = codecs.getincrementaldecoder("utf-8")()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            decoder.decode(chunk)
    decoder.decode(b"", final=True)

    return {
        "title": str(title),
        "path": str(path),
        "sha256": actual_hash,
        "raw_bytes": actual_bytes,
    }


def token_byte_lengths(tokens, tokenizer):
    """Return the raw UTF-8 byte length represented by each token ID."""
    token_ids = tokens.detach().cpu().tolist()

    if isinstance(tokenizer, ByteTokenizer):
        return [1] * len(token_ids)
    if isinstance(tokenizer, ByteBPETokenizer):
        return [tokenizer.token_byte_length(token_id) for token_id in token_ids]
    raise TypeError(f"Unsupported tokenizer type: {type(tokenizer).__name__}")


@torch.no_grad()
def evaluate_token_stream(
    model,
    tokens,
    byte_lengths,
    context_length,
    device="cpu",
    context_mode="tokens",
    byte_context=1024,
):
    """Evaluate every adjacent-token prediction exactly once.

    In token mode each input window contains at most context_length tokens.
    In bytes mode each input window contains at most byte_context raw bytes
    and at most context_length tokens. Context resets between windows.
    """
    if not isinstance(tokens, torch.Tensor) or tokens.ndim != 1:
        raise ValueError("Evaluation tokens must be a one-dimensional tensor.")
    if len(tokens) < 2:
        raise ValueError("Held-out text must contain at least two tokens.")

    _positive_integer("context_length", context_length)
    if context_mode not in {"tokens", "bytes"}:
        raise ValueError("context_mode must be 'tokens' or 'bytes'.")
    if context_mode == "bytes":
        _positive_integer("byte_context", byte_context)

    lengths = list(byte_lengths)
    if len(lengths) != len(tokens):
        raise ValueError("byte_lengths must contain one entry per token.")
    for value in lengths:
        _positive_integer("token byte length", value)

    prefix_bytes = [0]
    for value in lengths:
        prefix_bytes.append(prefix_bytes[-1] + value)

    model.eval()
    total_nll = 0.0
    prediction_count = 0
    predicted_byte_count = 0
    window_count = 0
    total_input_bytes = 0
    maximum_input_bytes = 0
    maximum_input_tokens = 0
    start = 0

    while start < len(tokens) - 1:
        maximum_end = min(start + context_length, len(tokens) - 1)

        if context_mode == "tokens":
            end = maximum_end
        else:
            byte_limit = prefix_bytes[start] + byte_context
            end = bisect.bisect_right(
                prefix_bytes,
                byte_limit,
                start + 1,
                maximum_end + 1,
            ) - 1
            if end <= start:
                raise ValueError(
                    "A token is larger than byte_context; increase byte_context."
                )

        input_token_count = end - start
        input_byte_count = prefix_bytes[end] - prefix_bytes[start]
        if input_token_count < 1:
            raise RuntimeError("Evaluation produced an empty input window.")
        if context_mode == "bytes" and input_byte_count > byte_context:
            raise AssertionError("Input window exceeded byte_context.")

        inputs = tokens[start:end].unsqueeze(0).to(
            device=device, dtype=torch.long
        )
        targets = tokens[start + 1:end + 1].unsqueeze(0).to(
            device=device, dtype=torch.long
        )
        _, loss = model(inputs, targets)

        if not torch.isfinite(loss).item():
            raise ValueError("Model returned a non-finite evaluation loss.")

        count = targets.numel()
        window_predicted_bytes = prefix_bytes[end + 1] - prefix_bytes[start + 1]

        total_nll += loss.item() * count
        prediction_count += count
        predicted_byte_count += window_predicted_bytes
        total_input_bytes += input_byte_count
        maximum_input_bytes = max(maximum_input_bytes, input_byte_count)
        maximum_input_tokens = max(maximum_input_tokens, input_token_count)
        window_count += 1

        # The last target becomes the first input in the next window.
        start = end

    expected_predictions = len(tokens) - 1
    expected_predicted_bytes = prefix_bytes[-1] - lengths[0]
    if prediction_count != expected_predictions:
        raise AssertionError("Evaluation did not score every next-token prediction once.")
    if predicted_byte_count != expected_predicted_bytes:
        raise AssertionError("Evaluation predicted-byte accounting is inconsistent.")

    cross_entropy = total_nll / prediction_count
    bits_per_byte = total_nll / (math.log(2.0) * predicted_byte_count)

    return {
        "tokens": len(tokens),
        "predictions": prediction_count,
        "predicted_bytes": predicted_byte_count,
        "negative_log_likelihood": total_nll,
        "cross_entropy": cross_entropy,
        "perplexity": math.exp(cross_entropy),
        "bits_per_token": cross_entropy / math.log(2.0),
        "bits_per_byte": bits_per_byte,
        "windows": window_count,
        "maximum_input_tokens": maximum_input_tokens,
        "maximum_input_bytes": maximum_input_bytes,
        "average_input_bytes": total_input_bytes / window_count,
    }


def evaluate_checkpoint(
    checkpoint_path,
    documents,
    device="cpu",
    context_mode="tokens",
    byte_context=1024,
):
    """Evaluate one checkpoint over multiple independent documents."""
    checkpoint_path = Path(checkpoint_path)
    checkpoint = load_checkpoint(checkpoint_path, device)
    cfg = ModelConfig(**checkpoint["config"])

    tokenizer_data = checkpoint.get("tokenizer")
    tokenizer = (
        tokenizer_from_dict(tokenizer_data)
        if tokenizer_data else ByteTokenizer()
    )
    if tokenizer.vocab_size != cfg.vocab_size:
        raise ValueError(
            f"Checkpoint vocabulary ({cfg.vocab_size}) does not match "
            f"tokenizer vocabulary ({tokenizer.vocab_size})."
        )

    model = OdinModel(cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    total_nll = 0.0
    total_predictions = 0
    total_predicted_bytes = 0
    total_raw_bytes = 0
    document_results = []

    for document in documents:
        if sha256_file(document["path"]) != document["sha256"]:
            raise ValueError("Document SHA-256 changed during evaluation: " + str(document["path"]))
        tokens, raw_bytes = load_token_data(document["path"], tokenizer)
        if raw_bytes != document["raw_bytes"]:
            raise ValueError(f"Document changed during evaluation: {document['path']}")

        lengths = token_byte_lengths(tokens, tokenizer)
        if sum(lengths) != raw_bytes:
            raise ValueError(
                f"Tokenizer byte coverage mismatch: {document['path']}"
            )

        metrics = evaluate_token_stream(
            model,
            tokens,
            lengths,
            cfg.context_length,
            device=device,
            context_mode=context_mode,
            byte_context=byte_context,
        )

        total_nll += metrics["negative_log_likelihood"]
        total_predictions += metrics["predictions"]
        total_predicted_bytes += metrics["predicted_bytes"]
        total_raw_bytes += raw_bytes

        document_results.append({
            **document,
            **metrics,
        })

    if total_predicted_bytes < 1:
        raise ValueError("Evaluation produced no predicted bytes.")

    aggregate_cross_entropy = total_nll / total_predictions
    aggregate_bpb = total_nll / (math.log(2.0) * total_predicted_bytes)

    result = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "tokenizer": type(tokenizer).__name__,
        "vocab_size": tokenizer.vocab_size,
        "context_length_tokens": cfg.context_length,
        "context_mode": context_mode,
        "byte_context": byte_context if context_mode == "bytes" else None,
        "documents": len(document_results),
        "raw_bytes": total_raw_bytes,
        "predictions": total_predictions,
        "predicted_bytes": total_predicted_bytes,
        "negative_log_likelihood": total_nll,
        "cross_entropy": aggregate_cross_entropy,
        "perplexity": math.exp(aggregate_cross_entropy),
        "bits_per_token": aggregate_cross_entropy / math.log(2.0),
        "aggregate_bits_per_byte": aggregate_bpb,
        "document_results": document_results,
    }

    del model, checkpoint
    return result


def evaluate_checkpoints(
    checkpoint_paths,
    documents,
    device="cpu",
    context_mode="tokens",
    byte_context=1024,
):
    """Evaluate checkpoints and compare each aggregate BPB to the first."""
    if not checkpoint_paths:
        raise ValueError("At least one checkpoint is required.")

    results = []
    for checkpoint_path in checkpoint_paths:
        results.append(
            evaluate_checkpoint(
                checkpoint_path,
                documents,
                device=device,
                context_mode=context_mode,
                byte_context=byte_context,
            )
        )

    baseline = results[0]["aggregate_bits_per_byte"]
    for result in results:
        result["difference_vs_first_percent"] = (
            (result["aggregate_bits_per_byte"] / baseline) - 1.0
        ) * 100.0
    return results


def _select_device(requested):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA was requested but is not available.")
        return "cuda"
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return "cpu"


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ODIN checkpoints using reproducible bits-per-byte metrics."
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        required=True,
        help="Checkpoint path. Repeat to compare multiple checkpoints; first is the baseline.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--data",
        action="append",
        help="Evaluation UTF-8 text file. Repeat for multiple documents.",
    )
    source_group.add_argument(
        "--manifest",
        help="JSON manifest containing a sources list with relative document paths.",
    )
    parser.add_argument(
        "--data-root",
        help="Root directory for paths in --manifest.",
    )
    parser.add_argument(
        "--context-mode",
        choices=("tokens", "bytes"),
        default="tokens",
    )
    parser.add_argument(
        "--byte-context",
        type=int,
        default=1024,
        help="Maximum raw input bytes per window in bytes context mode.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", required=True, help="JSON report output path.")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    try:
        if args.manifest and not args.data_root:
            parser.error("--data-root is required with --manifest.")
        if args.data_root and not args.manifest:
            parser.error("--data-root requires --manifest.")
        if args.context_mode == "bytes":
            _positive_integer("byte_context", args.byte_context)

        output_path = Path(args.output).resolve()
        if output_path.exists() and not args.overwrite:
            parser.error(f"Report already exists: {output_path}. Use --overwrite to replace it.")

        documents, dataset_info = load_evaluation_documents(
            data_paths=args.data,
            manifest_path=args.manifest,
            data_root=args.data_root,
        )

        protected_paths = {
            Path(document["path"]).resolve() for document in documents
        }
        protected_paths.update(Path(item).resolve() for item in args.checkpoint)
        if args.manifest:
            protected_paths.add(Path(args.manifest).resolve())
        if output_path in protected_paths:
            parser.error("Report output must not overwrite an input, checkpoint, or manifest.")

        device = _select_device(args.device)
        results = evaluate_checkpoints(
            args.checkpoint,
            documents,
            device=device,
            context_mode=args.context_mode,
            byte_context=args.byte_context,
        )

        report = {
            "experiment": "ODIN bits-per-byte evaluation",
            "device": device,
            "context_mode": args.context_mode,
            "byte_context": args.byte_context if args.context_mode == "bytes" else None,
            "dataset": dataset_info,
            "document_count": len(documents),
            "documents": documents,
            "results": results,
        }

        output_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(output_path)

        print("ODIN BPB evaluation")
        print("Device:", device)
        print("Context mode:", args.context_mode)
        print("Documents:", len(documents))
        print()
        for result in results:
            difference = result["difference_vs_first_percent"]
            print(
                f"{Path(result['checkpoint']).name}: "
                f"{result['aggregate_bits_per_byte']:.6f} BPB "
                f"({difference:+.2f}% vs first checkpoint)"
            )
        print()
        print("Report:", output_path)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
