# ODIN first pretraining run

This is the first practical pretraining path for the 6 GB RTX 3050 laptop GPU.
It uses ODIN's own byte tokenizer, Transformer, AdamW optimizer, validation
loop, and checkpoint format. No pretrained model weights or hosted inference
service are involved.

## 1. Download an attributed starter corpus

The downloader retrieves up to 100 curated English Wikipedia articles through
the MediaWiki API. It writes one text file per page, a data/sources.json
manifest, and an attribution index with article and revision-history links.

Wikipedia text is generally licensed under CC BY-SA 4.0. Reuse requires
attribution and compliance with ShareAlike terms. Review the license and
page-specific notices before approving the downloaded material. The legal
status of model weights trained on ShareAlike text can depend on interpretation;
this project does not make that determination for you.

~~~~powershell
python -m odin.wikipedia_corpus --max-articles 100
~~~~

The default is deliberately unapproved (use_allowed: false). After reviewing
the license and deciding that the intended use is permitted, download with
explicit acceptance:

~~~~powershell
python -m odin.wikipedia_corpus --max-articles 100 --accept-cc-by-sa-4.0
~~~~

Do not run the second command on top of a previous download unless you intend
to replace it. The downloader refuses to overwrite existing output by default.

## 2. Build and audit the corpus

~~~~powershell
python -m odin.corpus --root data/raw/wikipedia --manifest data/sources.json --output data/corpus.txt

python -m odin.corpus_audit --corpus data/corpus.txt --root data/raw/wikipedia --source-manifest data/sources.json --report runs/corpus-audit.json
~~~~

Read data/raw/wikipedia/ATTRIBUTION.md and runs/corpus-audit.json.
Do not train if the corpus is empty, the manifest is inconsistent, or the
license declarations have not been reviewed.

## 3. Check the actual training workload

The first-run model is approximately 14 million parameters: 8 Transformer
layers, width 384, 6 attention heads, and 1024 byte-token context. The preset
uses batch size 1, gradient accumulation 8, and CUDA FP16 mixed precision.
The conservative micro-batch is intentional; the earlier small synthetic
benchmark did not test this model configuration.

~~~~powershell
python -m odin.train --data data/corpus.txt --model-config config/first-pretraining-model.json --training-config config/first-pretraining-training.json --tokenizer artifacts/byte-tokenizer.json --device cuda --dry-run
~~~~

The preflight reports the exact parameter count, data volume, token workload,
and a lower bound for persistent training-state memory. That lower bound does
not include activations or temporary CUDA allocations.

## 4. Start the first run

Only after the audit and preflight succeed:

~~~~powershell
python -m odin.train --data data/corpus.txt --model-config config/first-pretraining-model.json --training-config config/first-pretraining-training.json --tokenizer artifacts/byte-tokenizer.json --device cuda --steps 2000 --checkpoint checkpoints/odin-first-pretrain.pt --metrics runs/first-pretraining/metrics.jsonl
~~~~

The run trains from random initialization. It writes checkpoints and metrics
locally; it does not change the default project configs. The training preset is
a starting experiment, not a claim that the resulting model is a capable
assistant.

## 5. Evaluate the result

Compare the final training and validation losses in
runs/first-pretraining/metrics.jsonl. A falling training loss with rising
validation loss is a sign of overfitting. A single run on this starter corpus
is a pipeline and learning experiment, not completion of broad pretraining.
Expand the corpus with diverse, reviewed sources before making capability
claims.

To resume the same run, add --resume and keep the data, model, tokenizer,
training settings, and checkpoint unchanged.
