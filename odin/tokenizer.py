import json
from array import array
from collections import Counter
from pathlib import Path


class ByteTokenizer:
    """Reversible UTF-8 byte tokenizer with a fixed 256-token vocabulary."""

    vocab_size = 256

    def encode_compact(self, text):
        """Encode into a compact one-byte-per-token buffer."""
        return array("B", text.encode("utf-8"))

    def encode(self, text):
        return list(self.encode_compact(text))

    def decode(self, tokens):
        return bytes(int(token) for token in tokens).decode("utf-8", errors="replace")

    def to_dict(self):
        return {"type": "byte", "version": 1, "vocab_size": self.vocab_size}


class ByteBPETokenizer:
    """Dependency-free byte-level BPE tokenizer trained from raw text."""

    base_vocab_size = 256

    def __init__(self, merges, metadata=None):
        self.merges = [(int(left), int(right)) for left, right in merges]
        self.metadata = dict(metadata or {})
        self._merge_ranks = {}
        self._pieces = [bytes([value]) for value in range(self.base_vocab_size)]

        for index, pair in enumerate(self.merges):
            token_id = self.base_vocab_size + index
            left, right = pair
            if left >= token_id or right >= token_id:
                raise ValueError(f"Invalid BPE merge {pair}: merge inputs must exist before token {token_id}.")
            if left < 0 or right < 0:
                raise ValueError("BPE token IDs cannot be negative.")
            if pair in self._merge_ranks:
                raise ValueError(f"Duplicate BPE merge: {pair}")
            self._merge_ranks[pair] = token_id
            self._pieces.append(self._pieces[left] + self._pieces[right])

        self.vocab_size = len(self._pieces)

    @classmethod
    def train(cls, text, vocab_size=512, min_frequency=2, metadata=None):
        """Learn merge rules from text. All initial symbols are UTF-8 bytes."""
        if vocab_size < cls.base_vocab_size:
            raise ValueError("vocab_size must be at least 256.")
        if min_frequency < 2:
            raise ValueError("min_frequency must be at least 2.")

        tokens = array("I")
        tokens.extend(text.encode("utf-8"))
        merges = []

        while len(merges) + cls.base_vocab_size < vocab_size and len(tokens) > 1:
            counts = Counter(zip(tokens, tokens[1:]))
            if not counts:
                break
            best_pair, frequency = min(
                counts.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if frequency < min_frequency:
                break

            new_token_id = cls.base_vocab_size + len(merges)
            merged = array("I")
            cursor = 0
            while cursor < len(tokens):
                if (
                    cursor + 1 < len(tokens)
                    and (tokens[cursor], tokens[cursor + 1]) == best_pair
                ):
                    merged.append(new_token_id)
                    cursor += 2
                else:
                    merged.append(tokens[cursor])
                    cursor += 1
            merges.append(best_pair)
            tokens = merged

        return cls(merges, metadata=metadata)

    @property
    def max_token_bytes(self):
        """Maximum raw-byte length represented by any vocabulary token."""
        return max(len(piece) for piece in self._pieces)

    def token_byte_length(self, token_id):
        """Return the raw-byte length represented by one token ID."""
        token_id = int(token_id)
        if token_id < 0 or token_id >= self.vocab_size:
            raise ValueError(f"Token ID out of range: {token_id}")
        return len(self._pieces[token_id])

    def encode_bytes_compact(self, data):
        """Encode arbitrary UTF-8 bytes into compact uint32 token IDs.

        This lower-level method is also used by the chunked token-cache writer,
        which must preserve byte sequences when a chunk ends mid-codepoint.
        """
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("data must be bytes-like.")
        tokens = array("I")
        tokens.extend(data)
        for index, (left, right) in enumerate(self.merges):
            merged_id = self.base_vocab_size + index
            merged = array("I")
            cursor = 0
            while cursor < len(tokens):
                if (
                    cursor + 1 < len(tokens)
                    and tokens[cursor] == left
                    and tokens[cursor + 1] == right
                ):
                    merged.append(merged_id)
                    cursor += 2
                else:
                    merged.append(tokens[cursor])
                    cursor += 1
            tokens = merged
        return tokens

    def encode_compact(self, text):
        """Encode text into a compact uint32 buffer rather than Python int objects."""
        if not isinstance(text, str):
            raise TypeError("text must be a string.")
        return self.encode_bytes_compact(text.encode("utf-8"))

    def encode(self, text):
        return list(self.encode_compact(text))

    def decode(self, tokens):
        output = bytearray()
        for token in tokens:
            token_id = int(token)
            if token_id < 0 or token_id >= self.vocab_size:
                raise ValueError(f"Token ID out of range: {token_id}")
            output.extend(self._pieces[token_id])
        return bytes(output).decode("utf-8", errors="replace")

    def to_dict(self):
        return {
            "type": "byte_bpe",
            "version": 1,
            "base_vocab_size": self.base_vocab_size,
            "vocab_size": self.vocab_size,
            "merges": [list(pair) for pair in self.merges],
            "metadata": self.metadata,
        }

    def save(self, path):
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        temporary.replace(destination)

    @classmethod
    def from_dict(cls, data):
        if data.get("type") != "byte_bpe" or data.get("version") != 1:
            raise ValueError("Unsupported BPE tokenizer format.")
        tokenizer = cls(data.get("merges", []), metadata=data.get("metadata", {}))
        if int(data.get("vocab_size", tokenizer.vocab_size)) != tokenizer.vocab_size:
            raise ValueError("Tokenizer vocabulary size does not match its merge table.")
        return tokenizer


def tokenizer_from_dict(data):
    tokenizer_type = data.get("type", "byte")
    if tokenizer_type == "byte":
        return ByteTokenizer()
    if tokenizer_type == "byte_bpe":
        return ByteBPETokenizer.from_dict(data)
    raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")


def load_tokenizer(path):
    source = Path(path)
    if not source.is_file():
        return ByteTokenizer()
    data = json.loads(source.read_text(encoding="utf-8"))
    return tokenizer_from_dict(data)
