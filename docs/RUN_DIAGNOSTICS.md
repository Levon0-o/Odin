# ODIN training run diagnostics (P9)

The run-report command reads ODIN's JSON Lines metrics and produces a machine-readable JSON summary plus a Markdown report. It does not load model weights, change checkpoints, or modify the metrics log.

## Generate a report

After a training run:

```powershell
python -m odin.run_report --metrics runs/odin-pretrain/metrics.jsonl --output-json runs/odin-pretrain/report.json --output-markdown runs/odin-pretrain/report.md
```

By default, the report selects the `run_id` from the last record in the metrics file. This is useful when one metrics file contains multiple appended runs. Select a specific run with `--run-id`:

```powershell
python -m odin.run_report --metrics runs/odin-pretrain/metrics.jsonl --run-id 20261214T193440Z --output-json runs/selected-run.json --output-markdown runs/selected-run.md --fail-on-warnings
```

## Report contents

- First and last step, unique metric-record count, and run identity.
- First/final training and validation losses, best validation loss and its step, validation regression from the best observed value, and final validation-minus-training gap.
- Median and p95 tokens/second, plus a clearly labelled extrapolation to tokens/day.
- Peak CUDA memory, maximum gradient norm, token counts, last elapsed time, precision mode, activation-checkpointing mode and data format when recorded.
- Warnings for non-monotonic step order or precision/activation settings changing within a run.
- SHA-256 of the metrics file in the JSON report.

The loader validates JSON syntax, required metrics, finite loss/throughput values, precision flags and precision-mode consistency. Legacy metrics without explicit BF16 or activation-checkpointing fields are interpreted as FP32/disabled.

## Interpretation

The lowest recorded validation loss is reported as the best observed step; the tool does not automatically promote or rewrite checkpoints. The final generalization gap is final validation loss minus final training loss. Review it alongside the full loss trajectory and the composition of training and validation data.

Throughput/day is extrapolated from logged tokens/second, not a sustained speed guarantee. Training metrics do not establish factual accuracy, instruction following or general language-model capability. The command summarizes available metrics; it cannot detect semantic dataset leakage or prove that a training corpus is suitable.
