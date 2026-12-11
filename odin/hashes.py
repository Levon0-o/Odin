import hashlib
from pathlib import Path


def sha256_file(path, chunk_size=1024 * 1024):
    """Hash a file incrementally without loading the complete file into memory."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive.")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
