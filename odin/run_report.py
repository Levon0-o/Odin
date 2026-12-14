"""Summarize ODIN JSONL training metrics into a reproducible run report."""

import argparse
import json
import math
import statistics
from pathlib import Path


class RunReportError(ValueError):
    """Raised when an experiment log cannot be interpreted safely."""


def _finite_number(record, key, line_number, *, minimum=None, strict_minimum=False):
    value = record.get(key)
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise RunReportError(
            f"Metrics line {line_number}: '{key}' must be a finite number."
        )
    value = float(value)
    if minimum is not None:
        invalid = value <= minimum if strict_minimum else value < minimum
        if invalid:
            relation = "greater than" if strict_minimum else "at least"
            raise RunReportError(
                f"Metrics line {line_number}: '{key}' must be {relation} {minimum}."
            )
    return value


def load_metric_records(path):
    """Load and validate JSONL metrics while retaining their append order."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Metrics file does not exist: {source}")

    records = []
    with source.open("r", encoding="utf-8") as stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as error:
                raise RunReportError(
                    f"Metrics line {line_number}: invalid JSON ({error.msg})."
                ) from error
            if not isinstance(record, dict):
                raise RunReportError(
                    f"Metrics line {line_number}: each record must be a JSON object."
                )

            run_id = record.get("run_id")
            if not isinstance(run_id, str) or not run_id.strip():
                raise RunReportError(
                    f"Metrics line {line_number}: 'run_id' must be a non-empty string."
                )
            step = record.get("step")
            if isinstance(step, bool) or not isinstance(step, int) or step < 1:
                raise RunReportError(
                    f"Metrics line {line_number}: 'step' must be a positive integer."
                )

            normalized = dict(record)
            for key in ("train_loss", "validation_loss"):
                normalized[key] = _finite_number(
                    record, key, line_number, minimum=0.0
                )
            normalized["tokens_per_second"] = _finite_number(
                record, "tokens_per_second", line_number, minimum=0.0,
                strict_minimum=True,
            )

            for key in ("steps_per_second", "learning_rate", "gradient_norm"):
                if key in record and record[key] is not None:
                    normalized[key] = _finite_number(
                        record,
                        key,
                        line_number,
                        minimum=0.0,
                    )

            for key in ("session_tokens_seen", "total_tokens_seen"):
                if key in record:
                    value = record[key]
                    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                        raise RunReportError(
                            f"Metrics line {line_number}: '{key}' must be a non-negative integer."
                        )

            fp16 = record.get("mixed_precision", False)
            bf16 = record.get("bfloat16", False)
            activation_checkpointing = record.get("activation_checkpointing", False)
            if not isinstance(fp16, bool) or not isinstance(bf16, bool):
                raise RunReportError(
                    f"Metrics line {line_number}: precision flags must be booleans."
                )
            if not isinstance(activation_checkpointing, bool):
                raise RunReportError(
                    f"Metrics line {line_number}: activation_checkpointing must be a boolean."
                )
            if fp16 and bf16:
                raise RunReportError(
                    f"Metrics line {line_number}: FP16 and BF16 cannot both be enabled."
                )

            expected_mode = "bf16" if bf16 else "fp16" if fp16 else "fp32"
            mode = record.get("precision_mode", expected_mode)
            if mode != expected_mode:
                raise RunReportError(
                    f"Metrics line {line_number}: precision_mode contradicts the FP16/BF16 flags."
                )

            normalized["precision_mode"] = expected_mode
            normalized["mixed_precision"] = fp16
            normalized["bfloat16"] = bf16
            normalized["activation_checkpointing"] = activation_checkpointing
            normalized["run_id"] = run_id
            normalized["step"] = step
            records.append(normalized)

    if not records:
        raise RunReportError("Metrics file contains no usable records.")
    return records


def _nearest_rank(values, percentile):
    ordered = sorted(float(value) for value in values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def summarize_run(records, run_id=None):
    """Create a loss, throughput, precision and run-integrity summary."""
    if not records:
        raise RunReportError("No metrics records were supplied.")

    selected_run_id = run_id or records[-1]["run_id"]
    selected = [record for record in records if record["run_id"] == selected_run_id]
    if not selected:
        raise RunReportError(f"No metrics records found for run_id '{selected_run_id}'.")

    warnings = []
    steps = [record["step"] for record in selected]
    if any(current <= previous for previous, current in zip(steps, steps[1:])):
        warnings.append(
            "Step numbers are not strictly increasing in append order; inspect the metrics log for duplicate or reordered entries."
        )

    precision_modes = sorted({record["precision_mode"] for record in selected})
    if len(precision_modes) > 1:
        warnings.append(
            "Precision mode changed within one run; check whether the metrics file contains mixed or inconsistent training settings."
        )

    checkpointing_modes = sorted(
        {record["activation_checkpointing"] for record in selected}
    )
    if len(checkpointing_modes) > 1:
        warnings.append(
            "Activation checkpointing changed within one run; check whether the metrics file combines separate training settings."
        )

    first = selected[0]
    last = selected[-1]
    best_validation = min(
        selected,
        key=lambda record: record["validation_loss"],
    )
    best_train = min(selected, key=lambda record: record["train_loss"])

    train_first = first["train_loss"]
    train_last = last["train_loss"]
    validation_first = first["validation_loss"]
    validation_last = last["validation_loss"]
    validation_regression = validation_last - best_validation["validation_loss"]

    token_rates = [record["tokens_per_second"] for record in selected]
    elapsed_values = [
        record["elapsed_seconds"]
        for record in selected
        if isinstance(record.get("elapsed_seconds"), (int, float))
        and not isinstance(record.get("elapsed_seconds"), bool)
        and math.isfinite(record["elapsed_seconds"])
        and record["elapsed_seconds"] > 0
    ]
    peak_memory_values = [
        record["peak_cuda_memory_mb"]
        for record in selected
        if isinstance(record.get("peak_cuda_memory_mb"), (int, float))
        and not isinstance(record.get("peak_cuda_memory_mb"), bool)
        and math.isfinite(record["peak_cuda_memory_mb"])
        and record["peak_cuda_memory_mb"] >= 0
    ]
    gradient_norm_values = [
        record["gradient_norm"]
        for record in selected
        if isinstance(record.get("gradient_norm"), (int, float))
        and math.isfinite(record["gradient_norm"])
        and record["gradient_norm"] >= 0
    ]

    return {
        "format_version": 1,
        "status": "warning" if warnings else "passed",
        "run_id": selected_run_id,
        "records_in_file": len(records),
        "records_in_run": len(selected),
        "first_step": steps[0],
        "last_step": steps[-1],
        "observed_step_count": len(set(steps)),
        "precision_modes": precision_modes,
        "activation_checkpointing_modes": checkpointing_modes,
        "loss": {
            "first_train": train_first,
            "last_train": train_last,
            "train_change": train_last - train_first,
            "best_train": best_train["train_loss"],
            "best_train_step": best_train["step"],
            "first_validation": validation_first,
            "last_validation": validation_last,
            "validation_change": validation_last - validation_first,
            "best_validation": best_validation["validation_loss"],
            "best_validation_step": best_validation["step"],
            "validation_regression_from_best": validation_regression,
            "final_generalization_gap": validation_last - train_last,
        },
        "throughput": {
            "median_tokens_per_second": statistics.median(token_rates),
            "p95_tokens_per_second": _nearest_rank(token_rates, 0.95),
            "estimated_tokens_per_day_at_median": int(
                statistics.median(token_rates) * 86_400
            ),
        },
        "resources": {
            "peak_cuda_memory_mb": max(peak_memory_values) if peak_memory_values else None,
            "maximum_gradient_norm": max(gradient_norm_values) if gradient_norm_values else None,
            "last_total_tokens_seen": last.get("total_tokens_seen"),
            "last_session_tokens_seen": last.get("session_tokens_seen"),
            "last_elapsed_seconds": elapsed_values[-1] if elapsed_values else None,
        },
        "configuration": {
            "precision_mode": last["precision_mode"],
            "activation_checkpointing": last["activation_checkpointing"],
            "data_format": last.get("data_format"),
        },
        "warnings": warnings,
        "interpretation": [
            "The best validation step is the lowest recorded validation loss, not an automatic checkpoint promotion.",
            "The final generalization gap is final validation loss minus final training loss; interpret it alongside the loss trajectory and dataset composition.",
            "Throughput-per-day is a mathematical extrapolation from logged tokens per second, not a sustained runtime guarantee.",
            "Metrics do not establish factual accuracy, instruction following, or general language-model capability.",
        ],
    }


def render_markdown(report):
    """Render a concise human-readable report from a validated summary."""
    loss = report["loss"]
    throughput = report["throughput"]
    resources = report["resources"]
    configuration = report["configuration"]
    lines = [
        "# ODIN training run report",
        "",
        f"- **Status:** {report['status']}",
        f"- **Run ID:** `{report['run_id']}`",
        f"- **Steps:** {report['first_step']} → {report['last_step']} ({report['observed_step_count']} unique records)",
        f"- **Precision:** {', '.join(report['precision_modes']).upper()}",
        f"- **Activation checkpointing:** {', '.join(str(value).lower() for value in report['activation_checkpointing_modes'])}",
        "",
        "## Loss",
        "",
        "| Metric | First | Last | Change |",
        "|---|---:|---:|---:|",
        f"| Training | {loss['first_train']:.5f} | {loss['last_train']:.5f} | {loss['train_change']:+.5f} |",
        f"| Validation | {loss['first_validation']:.5f} | {loss['last_validation']:.5f} | {loss['validation_change']:+.5f} |",
        "",
        f"Best validation loss: **{loss['best_validation']:.5f}** at step **{loss['best_validation_step']}**.",
        f"Validation change from best to final: {loss['validation_regression_from_best']:+.5f}.",
        f"Final generalization gap (validation − training): {loss['final_generalization_gap']:+.5f}.",
        "",
        "## Throughput and resources",
        "",
        f"- Median throughput: {throughput['median_tokens_per_second']:,.0f} tokens/s",
        f"- P95 throughput: {throughput['p95_tokens_per_second']:,.0f} tokens/s",
        f"- Extrapolated median tokens/day: {throughput['estimated_tokens_per_day_at_median']:,}",
        f"- Peak CUDA allocated memory: {resources['peak_cuda_memory_mb']:.1f} MB" if resources["peak_cuda_memory_mb"] is not None else "- Peak CUDA allocated memory: not recorded",
        f"- Maximum gradient norm: {resources['maximum_gradient_norm']:.5f}" if resources["maximum_gradient_norm"] is not None else "- Maximum gradient norm: not recorded",
        f"- Last total tokens seen: {resources['last_total_tokens_seen']:,}" if resources["last_total_tokens_seen"] is not None else "- Last total tokens seen: not recorded",
        "",
        "## Interpretation",
        "",
        *[f"- {item}" for item in report["interpretation"]],
    ]
    if report["warnings"]:
        lines.extend(["", "## Warnings", ""])
        lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def _write_text_atomic(path, text):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(
        description="Summarize ODIN training metrics into JSON and Markdown run reports."
    )
    parser.add_argument("--metrics", default="runs/odin-0/metrics.jsonl")
    parser.add_argument("--run-id", help="Select a particular run; default is the last run_id in the file.")
    parser.add_argument("--output-json", default="runs/training-report.json")
    parser.add_argument("--output-markdown", default="runs/training-report.md")
    parser.add_argument(
        "--fail-on-warnings",
        action="store_true",
        help="Return a non-zero exit code when run-integrity warnings are found.",
    )
    args = parser.parse_args()

    metrics_path = Path(args.metrics).resolve()
    json_path = Path(args.output_json).resolve()
    markdown_path = Path(args.output_markdown).resolve()
    if json_path == markdown_path:
        parser.error("--output-json and --output-markdown must be different files.")
    if metrics_path in (json_path, markdown_path):
        parser.error("Report outputs must not overwrite the metrics input.")

    try:
        records = load_metric_records(metrics_path)
        report = summarize_run(records, run_id=args.run_id)
        report["metrics_path"] = str(metrics_path)
        report["metrics_sha256"] = __import__("hashlib").sha256(
            metrics_path.read_bytes()
        ).hexdigest()
        _write_text_atomic(json_path, json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        _write_text_atomic(markdown_path, render_markdown(report))
    except (OSError, RunReportError, ValueError) as error:
        parser.error(str(error))

    print(f"Run report: {json_path}")
    print(f"Markdown report: {markdown_path}")
    print(f"Run: {report['run_id']} | steps: {report['first_step']}–{report['last_step']}")
    print(
        f"Best validation loss: {report['loss']['best_validation']:.5f} "
        f"at step {report['loss']['best_validation_step']}"
    )
    print(
        f"Median throughput: "
        f"{report['throughput']['median_tokens_per_second']:,.0f} tokens/s"
    )
    print(f"Precision: {report['configuration']['precision_mode'].upper()}")
    print(f"Status: {report['status']}")
    if args.fail_on_warnings and report["warnings"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
