"""Resource and workload estimates for ODIN training runs.

The memory figure is a lower bound for persistent FP32 parameters, gradients,
and AdamW state. It deliberately excludes activations, logits, CUDA context,
temporary workspaces, and allocator overhead.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class PreflightReport:
    parameter_count: int
    batch_size: int
    grad_accum_steps: int
    effective_batch_size: int
    context_length: int
    target_steps: int
    train_tokens: int
    validation_tokens: int
    tokens_per_optimizer_step: int
    planned_token_presentations: int
    equivalent_train_token_passes: float
    fp32_training_state_bytes: int
    activation_checkpointing: bool


def estimate_parameter_count(config) -> int:
    """Return the exact parameter count for ODIN's current tied-embedding model."""
    width = config.d_model
    hidden_width = (((8 * width) // 3 + 7) // 8) * 8
    embedding_parameters = config.vocab_size * width
    block_parameters = (
        4 * width * width
        + 3 * width * hidden_width
        + 2 * width
    )
    final_norm_parameters = width
    return (
        embedding_parameters
        + config.n_layers * block_parameters
        + final_norm_parameters
    )


def build_preflight_report(
    config,
    batch_size: int,
    grad_accum_steps: int,
    target_steps: int,
    train_tokens: int,
    validation_tokens: int,
    activation_checkpointing: bool = False,
) -> PreflightReport:
    """Validate workload dimensions and calculate transparent training estimates."""
    if not isinstance(activation_checkpointing, bool):
        raise TypeError("activation_checkpointing must be a boolean.")

    values = {
        "batch_size": batch_size,
        "grad_accum_steps": grad_accum_steps,
        "target_steps": target_steps,
        "train_tokens": train_tokens,
        "validation_tokens": validation_tokens,
    }
    for name, value in values.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{name} must be an integer.")
    for name in ("batch_size", "grad_accum_steps", "target_steps", "train_tokens"):
        if values[name] < 1:
            raise ValueError(f"{name} must be at least 1.")
    if validation_tokens < 0:
        raise ValueError("validation_tokens cannot be negative.")

    parameter_count = estimate_parameter_count(config)
    tokens_per_step = batch_size * grad_accum_steps * config.context_length
    planned_tokens = tokens_per_step * target_steps
    return PreflightReport(
        parameter_count=parameter_count,
        batch_size=batch_size,
        grad_accum_steps=grad_accum_steps,
        effective_batch_size=batch_size * grad_accum_steps,
        context_length=config.context_length,
        target_steps=target_steps,
        train_tokens=train_tokens,
        validation_tokens=validation_tokens,
        tokens_per_optimizer_step=tokens_per_step,
        planned_token_presentations=planned_tokens,
        equivalent_train_token_passes=planned_tokens / train_tokens,
        # FP32 weights + gradients + two FP32 AdamW moments: 4 + 4 + 8 bytes/parameter.
        fp32_training_state_bytes=parameter_count * 16,
        activation_checkpointing=activation_checkpointing,
    )


def _format_mib(value: int) -> str:
    return f"{value / (1024 ** 2):,.1f} MiB"


def format_preflight_report(report: PreflightReport) -> str:
    """Format the report without implying that the memory lower bound is a fit guarantee."""
    lines = [
        "ODIN TRAINING PREFLIGHT",
        f"Parameters: {report.parameter_count:,}",
        (
            f"Model context: {report.context_length:,} tokens | "
            f"micro-batch: {report.batch_size} | "
            f"gradient accumulation: {report.grad_accum_steps}"
        ),
        f"Effective batch: {report.effective_batch_size} sequences",
        f"Activation checkpointing: {'enabled' if report.activation_checkpointing else 'disabled'}",
        f"Tokens per optimizer step: {report.tokens_per_optimizer_step:,}",
        f"Target: {report.target_steps:,} steps",
        f"Planned token presentations: {report.planned_token_presentations:,}",
        (
            f"Equivalent train-token passes: "
            f"{report.equivalent_train_token_passes:.2f}"
        ),
        (
            f"Dataset: {report.train_tokens:,} train tokens | "
            f"{report.validation_tokens:,} validation tokens"
        ),
        (
            "Minimum persistent FP32 training-state memory: "
            f"{_format_mib(report.fp32_training_state_bytes)}"
        ),
        (
            "Memory figure excludes activations, logits, CUDA context, "
            "temporary workspaces and allocator overhead."
        ),
    ]
    if report.activation_checkpointing:
        lines.append(
            "Activation checkpointing recomputes Transformer blocks during backward; "
            "it can reduce activation memory but increases compute time. "
            "Parameter and optimizer-state memory are unchanged."
        )
    if report.equivalent_train_token_passes >= 100:
        lines.append(
            "WARNING: this run reuses the available training-token stream at least "
            "100 times. Expect severe overfitting; this is not meaningful capability "
            "training data."
        )
    return "\n".join(lines)
