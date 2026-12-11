import ctypes
import os
from pathlib import Path

import torch


def _candidate_libraries():
    configured = os.environ.get("ODIN_NATIVE_LIBRARY")
    if configured:
        yield Path(configured)

    root = Path(__file__).resolve().parents[1]
    names = (
        "odin_native.dll",
        "libodin_native.so",
        "libodin_native.dylib",
    )
    directories = (
        root / "build" / "native",
        root / "build" / "native" / "Release",
        root / "native" / "build",
    )
    for directory in directories:
        for name in names:
            yield directory / name


def _load_library():
    for candidate in _candidate_libraries():
        if not candidate.is_file():
            continue
        try:
            library = ctypes.CDLL(str(candidate))
            library.odin_matmul_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ]
            library.odin_matmul_f32.restype = ctypes.c_int
            library.odin_softmax_rows_f32.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_size_t, ctypes.c_size_t,
            ]
            library.odin_softmax_rows_f32.restype = ctypes.c_int
            return library
        except (OSError, AttributeError):
            continue
    return None


_LIBRARY = _load_library()


def native_available():
    """Return whether the optional ODIN C++ shared library was found."""
    return _LIBRARY is not None


def _require_library():
    if _LIBRARY is None:
        raise RuntimeError(
            "ODIN native backend is not built. See native/README.md for build instructions."
        )


def _float32_cpu_tensor(value, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor.")
    if value.device.type != "cpu":
        raise ValueError("The initial ODIN native backend accepts CPU tensors only.")
    return value.detach().to(dtype=torch.float32).contiguous()


def matmul(left, right):
    """Run 2D float32 matrix multiplication in ODIN's custom C++ CPU backend."""
    _require_library()
    left = _float32_cpu_tensor(left, "left")
    right = _float32_cpu_tensor(right, "right")
    if left.ndim != 2 or right.ndim != 2:
        raise ValueError("matmul expects two 2D tensors.")
    if left.shape[1] != right.shape[0]:
        raise ValueError("Matrix dimensions do not align for multiplication.")

    rows, inner = left.shape
    _, columns = right.shape
    if min(rows, inner, columns) < 1:
        raise ValueError("Matrix dimensions must be non-zero.")

    output = torch.empty((rows, columns), dtype=torch.float32)
    status = _LIBRARY.odin_matmul_f32(
        ctypes.c_void_p(left.data_ptr()),
        ctypes.c_void_p(right.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        rows,
        inner,
        columns,
    )
    if status != 0:
        raise RuntimeError(f"ODIN native matmul failed with status {status}.")
    return output


def softmax_rows(value):
    """Run stable row-wise softmax in ODIN's custom C++ CPU backend."""
    _require_library()
    value = _float32_cpu_tensor(value, "value")
    if value.ndim != 2:
        raise ValueError("softmax_rows expects a 2D tensor.")
    rows, columns = value.shape
    if min(rows, columns) < 1:
        raise ValueError("Matrix dimensions must be non-zero.")

    output = torch.empty_like(value)
    status = _LIBRARY.odin_softmax_rows_f32(
        ctypes.c_void_p(value.data_ptr()),
        ctypes.c_void_p(output.data_ptr()),
        rows,
        columns,
    )
    if status != 0:
        raise RuntimeError(f"ODIN native softmax failed with status {status}.")
    return output
