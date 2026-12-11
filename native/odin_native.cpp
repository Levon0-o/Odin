#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#if defined(_WIN32)
#define ODIN_EXPORT __declspec(dllexport)
#else
#define ODIN_EXPORT __attribute__((visibility("default")))
#endif

extern "C" {

// Return 0 on success; non-zero indicates invalid arguments.
// Inputs and output are row-major float32 matrices.
// This CPU reference implementation prioritizes clarity and parity, not speed.
ODIN_EXPORT int odin_matmul_f32(
    const float* left,
    const float* right,
    float* output,
    std::size_t rows,
    std::size_t inner,
    std::size_t columns
) {
    if (!left || !right || !output || rows == 0 || inner == 0 || columns == 0) {
        return 1;
    }

    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t column = 0; column < columns; ++column) {
            float sum = 0.0F;
            for (std::size_t index = 0; index < inner; ++index) {
                sum += left[row * inner + index] * right[index * columns + column];
            }
            output[row * columns + column] = sum;
        }
    }
    return 0;
}

// Stable softmax across each row of a row-major float32 matrix.
ODIN_EXPORT int odin_softmax_rows_f32(
    const float* input,
    float* output,
    std::size_t rows,
    std::size_t columns
) {
    if (!input || !output || rows == 0 || columns == 0) {
        return 1;
    }

    for (std::size_t row = 0; row < rows; ++row) {
        const float* source = input + row * columns;
        float* destination = output + row * columns;
        float maximum = -std::numeric_limits<float>::infinity();

        for (std::size_t column = 0; column < columns; ++column) {
            maximum = std::max(maximum, source[column]);
        }

        float denominator = 0.0F;
        for (std::size_t column = 0; column < columns; ++column) {
            const float value = std::exp(source[column] - maximum);
            destination[column] = value;
            denominator += value;
        }

        if (!std::isfinite(denominator) || denominator <= 0.0F) {
            return 2;
        }
        for (std::size_t column = 0; column < columns; ++column) {
            destination[column] /= denominator;
        }
    }
    return 0;
}

} // extern "C"
