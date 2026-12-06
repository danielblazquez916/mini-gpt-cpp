#include "mini_gpt/cuda/matmul.cuh"
#include "mini_gpt/cuda/device_buffer.cuh"
#include "mini_gpt/cuda/engine.cuh"
#include <limits>

namespace mini_gpt::cuda {

void matmul(const float* lhs, const float* rhs, float* output,
    std::size_t rows, std::size_t inner, std::size_t columns) {
    if (!rows || !inner || !columns) return;
    constexpr auto limit = static_cast<std::size_t>(std::numeric_limits<int>::max());
    if (rows > limit || inner > limit || columns > limit)
        throw std::overflow_error("GEMM dimensions exceed cuBLAS limits");
    detail::DeviceBuffer<float> left(rows * inner), right(inner * columns), result(rows * columns);
    detail::copy_to_device(left, lhs, rows * inner);
    detail::copy_to_device(right, rhs, inner * columns);
    BlasHandle blas;
    gemm(blas.get(), CUBLAS_OP_N, CUBLAS_OP_N,
        static_cast<int>(columns), static_cast<int>(rows), static_cast<int>(inner),
        right.get(), static_cast<int>(columns), left.get(), static_cast<int>(inner),
        detail::output_pointer(output, result));
    if (engine() == Engine::reference) synchronize();
    detail::copy_to_host(output, result, rows * columns);
}
} // namespace mini_gpt::cuda
