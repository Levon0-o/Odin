# ODIN chunked BPE token cache (P5)

ODIN's byte tokenizer can already map source files directly as one-byte token IDs. Byte-BPE data normally requires encoding the source text before training. The optional token cache moves that work into a reusable, verified binary artifact so training can memory-map compact int32 token IDs instead of retaining a Python text string and encoded token buffer for every run.

## Build a cache

Train or select the exact ODIN BPE tokenizer first:

```powershell
python -m odin.tokenizer_train --input data/corpus.txt --vocab-size 320 --output artifacts/tokenizer.json
python -m odin.token_cache --data data/corpus.txt --tokenizer artifacts/tokenizer.json --output artifacts/corpus.tokens.i32 --chunk-bytes 8388608
```

The cache builder reads binary source windows and adds look-ahead based on the tokenizer's maximum token byte length. It commits complete tokens, even when a token crosses the nominal chunk boundary, so chunks do not split UTF-8 code points or lose BPE merges across boundaries.

The output includes a JSON sidecar at `artifacts/corpus.tokens.i32.manifest.json`. It records the source fingerprint, tokenizer fingerprint, encoding parameters, token count, cache size, and cache SHA-256.

## Train from the cache

```powershell
python -m odin.train --data data/corpus.txt --token-cache artifacts/corpus.tokens.i32 --tokenizer artifacts/tokenizer.json --steps 300 --checkpoint checkpoints/odin-pretrain.pt
```

The trainer validates source bytes, tokenizer identity, cache size, and cache SHA-256 before memory-mapping the int32 token stream. The ordinary chronological train/validation split and training-batch sampler are then used unchanged.

A resume requires the same source, tokenizer, and token-cache contents. The token cache fingerprint is stored with checkpoint dataset metadata.

## Rebuild or validate

Rebuild after changing source bytes or the tokenizer. ODIN rejects a cache whose source or tokenizer fingerprints do not match. Do not edit the binary cache or its manifest manually.

## Limits

- This cache is for the custom byte-BPE tokenizer. ByteTokenizer already maps raw bytes directly and does not need a cache.
- Chunking bounds the source windows and avoids creating one giant encoded token array during cache construction, but the tokenizer still processes each bounded window through its merge table. It is not a GPU tokenizer.
- The cache reduces repeated tokenization work and lets training map compact IDs from disk; it does not reduce model activations, optimizer state, or required compute.
- Hash verification detects accidental mismatches, not maliciously forged manifests. Licence and permitted-use decisions remain the dataset maintainer's responsibility.
