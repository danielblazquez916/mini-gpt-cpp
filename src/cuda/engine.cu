#include "mini_gpt/cuda/engine.cuh"
#include "mini_gpt/cuda/memory.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace mini_gpt::cuda {
namespace {
thread_local Engine active_engine = Engine::reference;
void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
void check(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS status " + std::to_string(status));
}
struct PersistentHandle {
    cublasHandle_t handle = nullptr;
    PersistentHandle() { check(cublasCreate(&handle)); }
    ~PersistentHandle() { cublasDestroy(handle); }
};
struct Scratch {
    explicit Scratch(std::size_t count) : bytes(count * sizeof(float)), data(static_cast<float*>(allocate_device(bytes))) {}
    ~Scratch() { deallocate_device(data, bytes); }
    Scratch(const Scratch&) = delete;
    Scratch& operator=(const Scratch&) = delete;
    std::size_t bytes;
    float* data;
};

constexpr int threads = 128;
__device__ float reduce(float v, float* buffer, bool maximum) {
    const int i = threadIdx.x;
    buffer[i] = v;
    __syncthreads();
    for (int stride = threads / 2; stride; stride /= 2) {
        if (i < stride) buffer[i] = maximum ? fmaxf(buffer[i], buffer[i + stride]) : buffer[i] + buffer[i + stride];
        __syncthreads();
    }
    const float result = buffer[0];
    __syncthreads();
    return result;
}
__global__ void masked_softmax(float* scores, float* probabilities, const std::uint32_t* starts,
    int heads, int length) {
    const int row = blockIdx.x;
    const int query = row % length;
    const int batch = row / (heads * length);
    const int start = starts ? starts[batch * length + query] : 0;
    scores += row * length;
    probabilities += row * length;
    __shared__ float shared[threads];
    float maximum = -CUDART_INF_F;
    for (int key = threadIdx.x; key < length; key += threads) {
        if (key < start || key > query) scores[key] = -CUDART_INF_F;
        maximum = fmaxf(maximum, scores[key]);
    }
    maximum = reduce(maximum, shared, true);
    float sum = 0;
    for (int key = threadIdx.x; key < length; key += threads) {
        const float p = key >= start && key <= query ? expf(scores[key] - maximum) : 0.0F;
        probabilities[key] = p;
        sum += p;
    }
    sum = reduce(sum, shared, false);
    for (int key = threadIdx.x; key < length; key += threads)
        if (key >= start && key <= query) probabilities[key] /= sum;
}
__global__ void softmax_derivative(const float* p, float* dp, int length, float scale) {
    p += blockIdx.x * length;
    dp += blockIdx.x * length;
    __shared__ float shared[threads];
    float sum = 0;
    for (int key = threadIdx.x; key < length; key += threads)
        if (p[key] != 0) sum += p[key] * dp[key];
    sum = reduce(sum, shared, false);
    for (int key = threadIdx.x; key < length; key += threads)
        dp[key] = p[key] == 0 ? 0 : p[key] * (dp[key] - sum) * scale;
}
__global__ void heads_layout(const float* input, float* output, std::size_t size,
    int heads, int length, int dimension, bool merge) {
    const std::size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const auto component = i % dimension;
    const auto time = (i / dimension) % length;
    const auto head = (i / (dimension * length)) % heads;
    const auto batch = i / (dimension * length * heads);
    const auto j = ((batch * length + time) * heads + head) * dimension + component;
    if (merge) output[j] = input[i];
    else output[i] = input[j];
}
void batched(cublasHandle_t handle, cublasOperation_t ta, cublasOperation_t tb, int m, int n, int k,
    const float* a, int lda, long long stride_a, const float* b, int ldb, long long stride_b,
    float* c, int count, float alpha = 1) {
    const float beta = 0;
    check(cublasSgemmStridedBatched(handle, ta, tb, m, n, k, &alpha,
        a, lda, stride_a, b, ldb, stride_b, &beta, c, m, static_cast<long long>(m) * n, count));
}
} // namespace

void set_engine(Engine mode) noexcept { active_engine = mode; }
Engine engine() noexcept { return active_engine; }
void synchronize() { check(cudaDeviceSynchronize()); }

BlasHandle::BlasHandle() : owned_(engine() == Engine::reference) {
    if (owned_) check(cublasCreate(&handle_));
    else {
        static thread_local PersistentHandle persistent;
        handle_ = persistent.handle;
    }
}
BlasHandle::~BlasHandle() { if (owned_) cublasDestroy(handle_); }

void gemm(cublasHandle_t handle, cublasOperation_t ta, cublasOperation_t tb,
    int m, int n, int k, const float* a, int lda, const float* b, int ldb, float* c) {
    const float alpha = 1, beta = 0;
    const auto mode = engine();
    if (mode == Engine::reference || mode == Engine::fp32) {
        check(cublasSgemm(handle, ta, tb, m, n, k, &alpha, a, lda, b, ldb, &beta, c, m));
    } else {
        const auto compute = mode == Engine::tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F_FAST_16F;
        check(cublasGemmEx(handle, ta, tb, m, n, k, &alpha, a, CUDA_R_32F, lda,
            b, CUDA_R_32F, ldb, &beta, c, CUDA_R_32F, m, compute, CUBLAS_GEMM_DEFAULT));
    }
}

void attention_forward_device(const float* q, const float* k, const float* v,
    float* scores, float* probabilities, float* merged, const std::uint32_t* starts,
    int batches, int heads, int length, int dimension) {
    const int count = batches * heads;
    const long long vector_stride = static_cast<long long>(length) * dimension;
    const long long score_stride = static_cast<long long>(length) * length;
    const auto size = static_cast<std::size_t>(count) * vector_stride;
    Scratch context(size);
    BlasHandle blas;
    batched(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, length, length, dimension,
        k, dimension, vector_stride, q, dimension, vector_stride, scores, count,
        1.0F / std::sqrt(static_cast<float>(dimension)));
    masked_softmax<<<count * length, threads>>>(scores, probabilities, starts, heads, length);
    check(cudaGetLastError());
    batched(blas.get(), CUBLAS_OP_N, CUBLAS_OP_N, dimension, length, length,
        v, dimension, vector_stride, probabilities, length, score_stride, context.data, count);
    heads_layout<<<(size + 255) / 256, 256>>>(context.data, merged, size, heads, length, dimension, true);
    check(cudaGetLastError());
}

void attention_backward_device(const float* q, const float* k, const float* v,
    const float* p, const float* merged_gradient, float* dq, float* dk, float* dv,
    int batches, int heads, int length, int dimension) {
    const int count = batches * heads;
    const long long vector_stride = static_cast<long long>(length) * dimension;
    const long long score_stride = static_cast<long long>(length) * length;
    const auto size = static_cast<std::size_t>(count) * vector_stride;
    Scratch dc(size), dp(static_cast<std::size_t>(count) * score_stride);
    heads_layout<<<(size + 255) / 256, 256>>>(merged_gradient, dc.data, size, heads, length, dimension, false);
    check(cudaGetLastError());
    BlasHandle blas;
    batched(blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, length, length, dimension,
        v, dimension, vector_stride, dc.data, dimension, vector_stride, dp.data, count);
    batched(blas.get(), CUBLAS_OP_N, CUBLAS_OP_T, dimension, length, length,
        dc.data, dimension, vector_stride, p, length, score_stride, dv, count);
    softmax_derivative<<<count * length, threads>>>(p, dp.data, length,
        1.0F / std::sqrt(static_cast<float>(dimension)));
    check(cudaGetLastError());
    batched(blas.get(), CUBLAS_OP_N, CUBLAS_OP_N, dimension, length, length,
        k, dimension, vector_stride, dp.data, length, score_stride, dq, count);
    batched(blas.get(), CUBLAS_OP_N, CUBLAS_OP_T, dimension, length, length,
        q, dimension, vector_stride, dp.data, length, score_stride, dk, count);
}
} // namespace mini_gpt::cuda
