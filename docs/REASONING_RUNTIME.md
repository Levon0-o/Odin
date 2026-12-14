# ODIN Reasoning Runtime (P1 foundation)

The reasoning runtime establishes a versioned contract for structured plans and
tracks their progress. It is the interface between a future planner (including
a local-model adapter) and future task-execution modules.

It does **not** make the current randomly initialized language model capable of
reasoning, generate plans on its own, browse the web, run code, or execute tools.
The validation CLI checks supplied plans. A second CLI can ask a local ODIN checkpoint to propose a plan, then strictly validates its output.

## Plan contract

A plan contains the requested task, objective, observable acceptance criteria,
and 1–32 uniquely identified steps. Each step has a kind, description,
expected output, and explicit dependencies.

Supported step kinds: `understand`, `research`, `analyze`, `compute`,
`execute`, `verify`, and `deliver`.

Dependencies must refer to existing steps and form a directed acyclic graph.
Unknown fields are rejected rather than silently ignored. Plan schema version
1 is intentionally strict.

## Validation and review

`validate_plan` validates the proposal. `topological_steps` returns a stable
dependency-safe order. `review_plan` reports structural warnings for missing
verification or delivery steps, duplicate titles, and unusually large
dependency lists. Passing these checks does not prove that the plan is correct,
complete, safe, or feasible.

Print the JSON Schema:

```powershell
python -m odin.reasoning --schema
```

Validate a proposed plan:

```powershell
python -m odin.reasoning --validate-plan path\to\plan.json
```

## Progress state machine

`PlanExecution` tracks each step through:

`pending -> running -> completed | failed`

A step can start only after all declared dependencies are completed. A failed
step can be explicitly returned to pending with `retry_step`. State snapshots
are serializable and restored with checks that replay the audit events and
verify the saved statuses.

This is tracking, not execution. Future tool integration needs separate
permission checks, approval for consequential actions, input/output validation,
and an auditable execution boundary. A plan step never grants itself permission
to run a tool.

## Model integration

`ReasoningEngine` accepts an injected plan-generator adapter. It builds a
model-facing prompt, receives a JSON proposal, checks that the proposal still
addresses the original task, validates its structure, and returns review
findings. `OdinCheckpointPlanGenerator` provides the local checkpoint adapter;
its output is still subject to the same strict validation.

The next integration stage should connect this adapter to an ODIN checkpoint
and evaluate it on held-out planning tasks. JSON validity is not a reasoning
quality metric. The current model is still randomly initialized and must not
be represented as a capable planner until measured evaluations support that.

## Local checkpoint adapter

`OdinCheckpointPlanGenerator` loads only a local ODIN checkpoint, its matching model configuration, and its tokenizer. It uses the repository's own PyTorch model for inference; there is no hosted model or API dependency.

Example:

    python -m odin.reasoning_model --checkpoint checkpoints/odin-planner.pt --task "Investigate a technical issue" --device cuda --max-new-tokens 1024

The adapter uses greedy decoding, returns only newly generated tokens, and rejects a checkpoint whose tokenizer vocabulary does not match the model. It also checks the token budget before generation: if the full planning prompt plus the minimum response cannot fit the checkpoint's context window, it stops instead of silently truncating the task.

A useful planning checkpoint must be trained for structured-plan generation and have a sufficiently large context window. The current default model configuration has a 128-token context and cannot fit the full planning prompt. A randomly initialized or smoke-trained checkpoint should be expected to produce invalid output; the adapter's validation catches that rather than treating it as a valid plan.

## Training-data preparation

Reviewed task/plan pairs can be converted into ODIN's assistant-masked instruction format. Each input JSONL record has exactly these fields:

    {
      "id": "unique-example-id",
      "source": "where this example came from",
      "license": "exact licence or permission basis",
      "use_allowed": true,
      "task": "the original planning task",
      "plan": { "schema_version": 1, "task": "...", "objective": "...",
                "acceptance_criteria": ["..."], "steps": [] }
    }

Set `use_allowed` to true only after checking that the source terms permit the intended model-training use. ODIN validates the declaration but does not independently verify rights or licence compatibility.

Convert a reviewed source file and exclude the held-out benchmark:

    python -m odin.reasoning_data --input data/reasoning_train.jsonl --output data/reasoning_instructions.jsonl --evaluation data/reasoning_eval.example.jsonl

The converter validates every plan, requires task identity to match, rejects duplicate tasks/examples, rejects exact task overlap with the held-out benchmark, and writes a SHA-256 provenance manifest alongside the converted dataset.

Train a BPE tokenizer from the converted examples:

    python -m odin.tokenizer_train --input data/reasoning_instructions.jsonl --vocab-size 512 --output artifacts/reasoning-tokenizer.json

Before training, establish a base checkpoint on a sufficiently large, diverse and properly licensed text corpus using the same reasoning model configuration and tokenizer. Then instruction-tune that checkpoint:

    python -m odin.train --data data/reasoning_instructions.jsonl --data-format instructions --model-config config/reasoning-model.json --training-config config/reasoning-training.json --tokenizer artifacts/reasoning-tokenizer.json --init-from checkpoints/reasoning-base.pt --steps 300 --checkpoint checkpoints/odin-planner.pt --metrics runs/reasoning-planner/metrics.jsonl

The dedicated reasoning model configuration uses a 2048-token context; its small architecture and conservative batch size are a starting point, not a hardware-verified optimum. Confirm CUDA memory and run training preflight on the target machine before a full run. The instruction loader right-pads shorter conversations to a full context window and masks the padding from the loss, while keeping windows within their original conversation.

The included configuration and synthetic CI fixtures verify plumbing only. A small synthetic set is not enough to create a useful planner. Grow the training set with diverse, reviewed examples and keep evaluation cases separate.
## Held-out evaluation

`odin.reasoning_eval` runs a versioned JSONL benchmark against a local checkpoint. The example dataset is `data/reasoning_eval.example.jsonl`; it contains planning tasks and required step kinds, not target answers to train on.

Example:

    python -m odin.reasoning_eval --checkpoint checkpoints/odin-planner.pt --dataset data/reasoning_eval.example.jsonl --output runs/reasoning-eval.json --device cuda --max-new-tokens 1024

The report records plan-validity rate, minimum-step compliance, required-kind coverage, verification rate, delivery rate, per-case failures, and SHA-256 fingerprints of the checkpoint and dataset. Keep benchmark cases out of the training corpus and compare checkpoints on the same held-out dataset version.

These are structural planning metrics only. They do not grade factual accuracy, semantic reasoning, safety, feasibility, or whether the proposed steps actually solve the task. A high JSON-validity rate alone is not evidence of intelligence.
## Tests

`tests/test_reasoning.py` covers validation, malformed proposals, DAG ordering,
cycle detection, review findings, injected planner behavior, state transitions,
retry behavior, and snapshot integrity. `tests/test_reasoning_model.py` covers
local checkpoint loading, tokenizer/model compatibility, context-budget checks,
generated-token extraction, and strict plan validation. `tests/test_reasoning_eval.py`
covers benchmark loading, input validation, and aggregate metric calculations.
