#include "mini_gpt/training_step.hpp"

#ifdef MINI_GPT_ENABLE_CUDA
#include "mini_gpt/cuda/engine.cuh"
#include "mini_gpt/cuda/backward.cuh"
#include "mini_gpt/cuda/memory.cuh"
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace mini_gpt {
namespace {
using Clock = std::chrono::steady_clock;
double seconds(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

void scale_gradients(const AdamWParameters& parameters, float scale) {
    for (const auto& parameter : parameters) {
#ifdef MINI_GPT_ENABLE_CUDA
        cuda::scale(parameter.gradient->raw_data(), parameter.gradient->size(), scale);
#else
        for (float& value : parameter.gradient->data()) value *= scale;
#endif
    }
}
}

UpdateMetrics train_update(GPT& model, AdamW& optimizer, std::span<const SequenceBatch> batches,
    double clipping, double& loss_scale, double effective_rate) {
    if (!std::isfinite(loss_scale) || loss_scale < 1 || loss_scale > 65536)
        throw std::invalid_argument("Loss scale must be in [1, 65536]");
    UpdateMetrics result;
    for (const auto& batch : batches) {
        const auto supervised = batch.mask.empty() ? batch.inputs.size() :
            static_cast<std::size_t>(std::count(batch.mask.begin(), batch.mask.end(), std::uint8_t{1}));
        if (!supervised || supervised != batch.supervised_tokens)
            throw std::invalid_argument("Invalid microbatch supervised token count");
        result.positions += batch.inputs.size();
        result.real += batch.real_tokens;
        result.supervised += batch.supervised_tokens;
    }
    if (!result.supervised) throw std::invalid_argument("Empty update");
    result.microsteps = batches.size();
    const auto begin = Clock::now();
#ifdef MINI_GPT_ENABLE_CUDA
    struct EngineRestore {
        cuda::Engine initial = cuda::engine();
        ~EngineRestore() { cuda::set_engine(initial); }
    } restore;
#endif
    for (;;) {
        model.zero_grad();
        result.loss = 0;
        try {
            for (const auto& batch : batches) {
                const auto micro_start = Clock::now();
                const double weight = static_cast<double>(batch.supervised_tokens) / result.supervised;
                const auto loss = model.backward(batch.inputs, batch.batch_size, batch.seq_len,
                    batch.targets, batch.mask, batch.segment_starts, weight * loss_scale);
                result.loss += loss * weight;
#ifdef MINI_GPT_ENABLE_CUDA
                if (cuda::engine() != cuda::Engine::reference) cuda::synchronize();
#endif
                result.microbatch_seconds += seconds(micro_start);
            }
            if (loss_scale != 1) scale_gradients(optimizer.parameters(), static_cast<float>(1 / loss_scale));
            result.norm_before = clip_gradients(optimizer.parameters(), clipping);
            if (!std::isfinite(result.loss) || !std::isfinite(result.norm_before))
                throw std::overflow_error("Nonfinite training loss or gradient");
            break;
        } catch (const std::overflow_error&) {
#ifdef MINI_GPT_ENABLE_CUDA
            if (cuda::engine() == cuda::Engine::fp16) {
                ++result.overflow_retries;
                if (loss_scale > 1) loss_scale = std::max(1.0, loss_scale / 2);
                else cuda::set_engine(cuda::Engine::fp32);
                continue;
            }
#endif
            throw;
        }
    }
    result.clipping_factor = result.norm_before > clipping ? clipping / result.norm_before : 1.0;
    result.norm_after = result.norm_before * result.clipping_factor;
    optimizer.set_learning_rate(static_cast<float>(effective_rate));
    const auto optimizer_start = Clock::now();
    optimizer.step();
#ifdef MINI_GPT_ENABLE_CUDA
    if (cuda::engine() != cuda::Engine::reference) cuda::synchronize();
    cuda::trim_device_cache(768ULL * 1024 * 1024);
#endif
    result.optimizer_seconds = seconds(optimizer_start);
    result.seconds = seconds(begin);
    return result;
}

} // namespace mini_gpt
