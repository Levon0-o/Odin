# Controlled training experiments

ODIN's learning-rate sweep compares training runs under a fixed experimental
contract instead of choosing a learning rate from training loss alone.

## What stays fixed

Every trial:
- starts from random initialization with the same explicit seed;
- uses the same training corpus, model architecture, tokenizer, token cache,
  batch size, gradient accumulation, optimizer settings, and optimizer-step budget;
- receives a separate checkpoint and metrics file; and
- is evaluated on the exact same independent evaluation documents.

Only the base learning rate changes. The minimum learning rate is scaled by the
same ratio as the source training configuration, preserving the shape of the
configured schedule. When \`--steps\` is supplied, the LR decay horizon is set to
that step budget and the warmup fraction is preserved.

The runner does not resume a previous checkpoint or initialize from another
model. That is deliberate: all candidates begin from the same random weights
and the same random-number seed so the learning-rate comparison is controlled.

## Run a sweep

Use the independent evaluation corpus, not the training corpus or the trainer's
internal validation split. Example using the project's 24-document test
manifest and the clean BPE cache:

\`\`\`powershell
.\\.venv\\Scripts\\python.exe -m odin.lr_sweep \`
    --data data/corpus.txt \`
    --model-config runs/bpe-clean-768-model.json \`
    --training-config runs/bpe-clean-768-training.json \`
    --tokenizer artifacts/byte-bpe-clean-768.json \`
    --token-cache artifacts/corpus-bpe-clean-768.int32 \`
    --evaluation-manifest data/test-sources.json \`
    --evaluation-data-root data/raw-test/wikipedia \`
    --learning-rates 0.0001,0.0002,0.0003 \`
    --steps 2000 \`
    --seed 42 \`
    --device cuda \`
    --context-mode bytes \`
    --byte-context 1024 \`
    --output-dir runs/p9-learning-rate-sweep
\`\`\`

The example paths are local experiment artifacts and may not exist in a clean
clone. Use the model, training, tokenizer, cache, corpus, and independent
evaluation files that belong to the experiment being measured.

To compare standalone evaluation files instead of a manifest, repeat
\`--evaluation-data path\\to\\document.txt\`. The manifest and file-list modes
are mutually exclusive.

## Output

The output directory must be new or empty. ODIN will not silently overwrite
existing experiment artifacts. Each trial receives:
- \`training-config.json\`: the exact settings used;
- \`checkpoint.pt\`: its resulting model and optimizer checkpoint; and
- \`metrics.jsonl\`: the trainer's machine-readable measurements.

\`report.json\` is written atomically after every trial. It records input hashes,
evaluation-document hashes, the comparison contract, per-trial training
throughput/validation metrics, per-trial BPB, and the best tested learning
rate. A failed trial is recorded before the runner stops; pass
\`--continue-on-error\` to continue with the remaining candidates.

The ranking criterion is aggregate bits-per-byte on the independent evaluation
set. The first candidate is the percentage-comparison baseline. Training
validation loss, tokens/second, elapsed time, and peak CUDA memory are reported
alongside BPB but are not substituted for the held-out score.

## Interpretation

This is a candidate selector, not proof that one learning rate is universally
optimal. A small BPB difference can be noise, especially after a short run or
on a small evaluation set. Repeat promising comparisons with a second seed,
then increase the training budget and confirm the ranking on another untouched
evaluation set before adopting a preset.

A lower BPB means lower average next-token negative log-likelihood per
predicted UTF-8 byte on this evaluation set. It does not directly measure
instruction following, reasoning quality, factual accuracy, or assistant
usefulness. Synthetic hardware benchmark speed also does not replace the real
training throughput measured by these runs.
