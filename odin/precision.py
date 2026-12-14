"""Validated precision-mode selection shared by training and profiling."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PrecisionMode:
    name: str
    mixed_precision: bool
    bfloat16: bool
    autocast_dtype: torch.dtype | None
    use_grad_scaler: bool


def resolve_precision_mode(device, *, fp16_requested=False, bf16_requested=False):
    """Resolve FP32/FP16/BF16 and enforce hardware constraints.

    FP16 retains the existing CPU fallback to FP32. BF16 is explicitly
    CUDA-only because it is requested as a hardware-specific training mode.
    """
    if device not in ("cpu", "cuda"):
        raise ValueError("device must be 'cpu' or 'cuda'.")
    if not isinstance(fp16_requested, bool) or not isinstance(bf16_requested, bool):
        raise TypeError("FP16 and BF16 precision flags must be booleans.")
    if fp16_requested and bf16_requested:
        raise ValueError("FP16 and BF16 cannot be enabled together.")

    if device == "cpu":
        if bf16_requested:
            raise ValueError("BF16 training currently requires CUDA.")
        # Preserve the established behavior: an FP16 request on CPU falls
        # back to safe FP32 operations.
        return PrecisionMode(
            name="fp32",
            mixed_precision=False,
            bfloat16=False,
            autocast_dtype=None,
            use_grad_scaler=False,
        )

    if bf16_requested:
        if not torch.cuda.is_bf16_supported():
            raise ValueError(
                "BF16 was requested, but the selected CUDA device does not report BF16 support."
            )
        return PrecisionMode(
            name="bf16",
            mixed_precision=False,
            bfloat16=True,
            autocast_dtype=torch.bfloat16,
            use_grad_scaler=False,
        )

    if fp16_requested:
        return PrecisionMode(
            name="fp16",
            mixed_precision=True,
            bfloat16=False,
            autocast_dtype=torch.float16,
            use_grad_scaler=True,
        )

    return PrecisionMode(
        name="fp32",
        mixed_precision=False,
        bfloat16=False,
        autocast_dtype=None,
        use_grad_scaler=False,
    )
