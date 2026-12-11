# ODIN native CPU reference backend

This directory contains ODIN's first custom native numerical operations.

## Build on Windows

Install CMake and a C++17 compiler (Visual Studio Build Tools with the Desktop development with C++ workload).

From the repository root:

```powershell
cmake -S native -B build/native
cmake --build build/native --config Release
$env:ODIN_NATIVE_LIBRARY = (Resolve-Path .\build\native\Release\odin_native.dll).Path
python -c "from odin.native_backend import native_available; print(native_available())"
```

## Build on Linux

```bash
cmake -S native -B build/native -DCMAKE_BUILD_TYPE=Release
cmake --build build/native --config Release
export ODIN_NATIVE_LIBRARY="$PWD/build/native/libodin_native.so"
```

## Operations

- `matmul(left, right)`: 2D row-major float32 matrix multiplication.
- `softmax_rows(value)`: numerically stable row-wise softmax.

The first implementation is CPU-only, intentionally simple, and intended as a correctness reference. It is not yet wired into Transformer training or autograd, and the naive matrix multiplication is not expected to outperform optimized PyTorch. The next step is numerical parity testing, then profiling and adding optimized kernels only where they are justified.
