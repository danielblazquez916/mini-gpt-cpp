#pragma once
#include <cublas_v2.h>
#include <cstddef>
#include <cstdint>

namespace mini_gpt::cuda {
enum class Engine { reference, fp32, tf32, fp16 };
void set_engine(Engine engine) noexcept;
Engine engine() noexcept;
void synchronize();

// These operations use the same default stream as the tensor registry.
class BlasHandle {
public:
    BlasHandle();
    ~BlasHandle();
    BlasHandle(const BlasHandle&) = delete;
    BlasHandle& operator=(const BlasHandle&) = delete;
    cublasHandle_t get() const noexcept { return handle_; }
private:
    cublasHandle_t handle_ = nullptr;
    bool owned_ = false;
};
void gemm(cublasHandle_t handle, cublasOperation_t trans_a, cublasOperation_t trans_b,
    int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c);

void attention_forward_device(const float* q, const float* k, const float* v,
    float* scores, float* probabilities, float* merged, const std::uint32_t* starts,
    int batches, int heads, int length, int dimension);
void attention_backward_device(const float* q, const float* k, const float* v,
    const float* probabilities, const float* merged_gradient,
    float* dq, float* dk, float* dv, int batches, int heads, int length, int dimension);
} // namespace mini_gpt::cuda
