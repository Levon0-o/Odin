# P14 — Conversational Evaluation and Instruction-Data Readiness

## Why this milestone exists

P9 Trial 03 is a valid next-token language-model checkpoint. Its training records use
\`data_format: text\`, and its reported 1.788314 bits-per-byte result measures prediction
on the fixed independent text evaluation set. Neither result measures whether ODIN
follows instructions or conducts a conversation.

The JARVIS provider supplies a chat prompt at inference time. A runtime prompt does
not substitute for instruction examples in the model's training data.

P14 adds two pieces of measurement infrastructure around the existing assistant-only
instruction fine-tuning path:

1. A fixed held-out conversation benchmark to compare a checkpoint before and after
   instruction fine-tuning.
2. An instruction dataset audit that calls the same loader as the trainer and checks
   the exact train/validation windows, tokenizer, role sequence, duplicate content,
   source declarations and assistant-only target counts.

Neither command trains a model or modifies a checkpoint.

## 1. Record a P9 baseline

From the repository root, evaluate the existing best P9 checkpoint:

\`\`\`powershell
.\.venv\Scripts\python.exe -m odin.conversation_eval \`
    --checkpoint "runs\\p9-learning-rate-sweep\\trial-03\\checkpoint.pt" \`
    --dataset "data\\conversation_eval.v1.jsonl" \`
    --output "runs\\p14-baseline-trial03.json" \`
    --device cuda
\`\`\`

The benchmark uses a fixed set of short single-turn and multi-turn prompts. The
default sampling is greedy top-k 1 with temperature 0.1, so repeated evaluations
use the same decoding settings.

The report records:
- Checkpoint and benchmark SHA-256 hashes.
- Model ID, device and decoding settings.
- Successful and non-empty response rates.
- Expected phrase-group coverage and fully matched case rate.
- Per-case response text, coverage and generation errors.

### Metric boundary

Expected phrase coverage is a **lexical proxy**, not a semantic grader. It can miss
a correct answer that uses different wording, and it can reward a phrase appearing
in an incorrect answer. It does not establish factuality, reasoning quality, safety,
or general intelligence. Keep the same benchmark and decoding settings when
comparing checkpoints, and inspect the per-case responses.

The benchmark file is evaluation-only. Do not feed it to instruction fine-tuning.

## 2. Prepare an instruction dataset

Create \`data/instructions.jsonl\` using one JSON object per line. Each record must
contain a unique ID, source declaration, exact licence/terms declaration,
\`use_allowed: true\`, and an alternating conversation ending with an assistant reply.

Example shape:

\`\`\`json
{"id":"unique-example-001","source":"source title or URL","license":"exact licence and relevant terms","use_allowed":true,"messages":[{"role":"system","content":"Optional task instruction."},{"role":"user","content":"The user request."},{"role":"assistant","content":"The intended answer."}]}
\`\`\`

Dataset authors must check the actual source terms and permissions before setting
\`use_allowed\` to true. ODIN validates that the declaration exists; it does not
independently verify copyright, licences, source terms, ownership or permission.
Do not use the contents of \`data/raw-test/\` or \`data/test-sources.json\` for training:
those files are reserved for independent evaluation.

Build examples that cover distinct capabilities, rather than many paraphrases of
one narrow topic: direct factual answers, short explanations, arithmetic, units,
summarization, language tasks, multi-turn follow-ups, uncertainty, and clear response
format constraints. Include the conversational context needed to answer each request.
Review every expected answer for correctness before approving a source for training.

Do not use the held-out conversation benchmark as training data. Keep a separate
private test set for any examples used during iterative dataset curation.

## 3. Audit the instruction dataset

Use the exact BPE tokenizer from the P9 checkpoint and the same context length:

\`\`\`powershell
.\.venv\Scripts\python.exe -m odin.instruction_audit \`
    --data "data\\instructions.jsonl" \`
    --tokenizer "artifacts\\byte-bpe-clean-768.json" \`
    --context-length 1024 \`
    --validation-fraction 0.1 \`
    --seed 42 \`
    --report "runs\\p14-instruction-audit.json"
\`\`\`

The audit invokes \`load_instruction_dataset\`, which is also used by
\`odin.train --data-format instructions\`. It therefore checks:
- JSONL records, unique IDs and normalized conversation duplicates.
- Required source/licence declarations and \`use_allowed: true\`.
- Message order and a final assistant response.
- Tokenizer compatibility at the supplied context length.
- Non-empty train and validation splits with supervised assistant target windows.
- Counts of train/validation conversations and supervised assistant tokens.

Warnings flag small datasets, narrow source/licence declarations and small validation
splits. A passed audit does not establish that the answer content is correct, the
dataset is representative, or the declared permissions are valid.

## 4. Fine-tune only after review

The existing trainer already supports the required two-stage path:
\`--init-from\` loads only the ODIN model weights from a compatible checkpoint and
starts a fresh optimizer. The model configuration and tokenizer must match exactly.
Instruction loss is applied to assistant response tokens and the
\`<|assistant_end|>\` marker; user/system prompt tokens are context and are not
supervised targets.

After reviewing the audit report, create a separate fine-tuning config with a
conservative learning rate and a step budget informed by the number of approved
assistant target tokens. Do not reuse the P9 learning-rate sweep config unchanged:
P9 was a text-pretraining experiment, not an instruction fine-tuning prescription.

Example command shape (replace the training-config path with the reviewed config):

\`\`\`powershell
.\.venv\Scripts\python.exe -m odin.train \`
    --data "data\\instructions.jsonl" \`
    --data-format instructions \`
    --model-config "runs\\bpe-clean-768-model.json" \`
    --training-config "config\\p14-instruction-training.json" \`
    --tokenizer "artifacts\\byte-bpe-clean-768.json" \`
    --init-from "runs\\p9-learning-rate-sweep\\trial-03\\checkpoint.pt" \`
    --steps 1000 \`
    --checkpoint "checkpoints\\odin-p14-instruction.pt" \`
    --metrics "runs\\p14-instruction\\metrics.jsonl" \`
    --save-interval 50
\`\`\`

The step count above is an example command value, not a recommended budget for an
unknown dataset. Run the trainer's \`--dry-run\` first and review the reported effective
batch, token counts, hardware memory estimate, and assistant-only target counts.
Use a new checkpoint path; never overwrite P9 Trial 03.

## 5. Compare before and after

Run the same conversation benchmark against the fine-tuned checkpoint:

\`\`\`powershell
.\.venv\Scripts\python.exe -m odin.conversation_eval \`
    --checkpoint "checkpoints\\odin-p14-instruction.pt" \`
    --dataset "data\\conversation_eval.v1.jsonl" \`
    --output "runs\\p14-after-instruction.json" \`
    --device cuda
\`\`\`

Compare the two JSON reports and manually inspect every benchmark response.
A gain in expected phrase coverage alone is not sufficient. Check that improvements
are not caused by repetitive phrase insertion, and test additional prompts not
included in the benchmark.

## Current limits

P14 provides reproducible evaluation and data-readiness checks. It does not ship a
large training dataset, independently license third-party content, change the model
architecture, improve the existing P9 checkpoint by itself, or claim assistant-level
capability. The current 14.46M-parameter model and small pretraining corpus place
real limits on attainable general-purpose performance; instruction fine-tuning
cannot replace broad foundational pretraining.
