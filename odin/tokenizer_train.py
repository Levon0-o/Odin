import argparse
import hashlib
from pathlib import Path

from odin.tokenizer import ByteBPETokenizer


def main():
    parser = argparse.ArgumentParser(
        description="Train ODIN's byte-level BPE tokenizer from raw text."
    )
    parser.add_argument("--input", default="data/train.txt")
    parser.add_argument("--output", default="artifacts/tokenizer.json")
    parser.add_argument("--vocab-size", type=int, default=320)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    args = parser.parse_args()

    source = Path(args.input)
    raw = source.read_bytes()
    text = raw.decode("utf-8")
    if not 0.0 < args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be between 0 and 1.")
    if len(text) < 2:
        parser.error("Input text is too short to train a tokenizer.")

    train_chars = max(1, min(len(text) - 1, int(len(text) * (1.0 - args.validation_fraction))))
    training_text = text[:train_chars]
    training_bytes = training_text.encode("utf-8")
    tokenizer = ByteBPETokenizer.train(
        training_text,
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
        metadata={
            "source": str(source),
            "training_sha256": hashlib.sha256(training_bytes).hexdigest(),
            "training_bytes": len(training_bytes),
            "validation_fraction_excluded": args.validation_fraction,
            "algorithm": "greedy_frequency_byte_bpe_v1",
        },
    )
    tokenizer.save(args.output)
    print(f"Tokenizer saved: {args.output}")
    print(f"Vocabulary size: {tokenizer.vocab_size}")
    print(f"Learned merges: {len(tokenizer.merges)}")
    print("No pretrained vocabulary or tokenizer was used.")


if __name__ == "__main__":
    main()
