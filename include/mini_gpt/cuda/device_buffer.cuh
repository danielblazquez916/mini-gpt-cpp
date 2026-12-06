#pragma once

#include "mini_gpt/cuda/memory.cuh"
#include "mini_gpt/cuda/registry.cuh"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace mini_gpt::cuda::detail {
inline void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

// Lazily allocate scratch only for pointers without a registry allocation.
// Scratch is reused on the same CUDA default stream.
template<class T> class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count) : bytes_(count * sizeof(T)) {}
    ~DeviceBuffer() { deallocate_device(owned_, bytes_); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    T* get() {
        if (alias_) return alias_;
        if (!owned_ && bytes_) owned_ = static_cast<T*>(allocate_device(bytes_));
        return owned_;
    }
    void alias(T* pointer) { alias_ = pointer; }
private:
    std::size_t bytes_;
    T* owned_ = nullptr;
    T* alias_ = nullptr;
};

template<class T> void copy_to_device(DeviceBuffer<T>& buffer, const T* source, std::size_t count) {
    if (!count) return;
    if (is_registered(source)) buffer.alias(static_cast<T*>(device_for_host(source)));
    else check_cuda(cudaMemcpy(buffer.get(), source, count * sizeof(T), cudaMemcpyHostToDevice), "upload");
}
template<class T> T* output_pointer(T* output, DeviceBuffer<T>& scratch) {
    return is_registered(output) ? static_cast<T*>(device_for_host(output)) : scratch.get();
}
template<class T> void copy_to_host(T* output, DeviceBuffer<T>& scratch, std::size_t count) {
    if (!count) return;
    if (is_registered(output)) mark_device_modified(output);
    else check_cuda(cudaMemcpy(output, scratch.get(), count * sizeof(T), cudaMemcpyDeviceToHost), "download");
}
} // namespace mini_gpt::cuda::detail
