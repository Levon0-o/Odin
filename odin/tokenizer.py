class ByteTokenizer:
    """Simple reversible UTF-8 byte tokenizer; vocabulary is exactly 0..255."""

    vocab_size = 256

    def encode(self, text: str) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, tokens: list[int]) -> str:
        return bytes(int(t) for t in tokens).decode("utf-8", errors="replace")
