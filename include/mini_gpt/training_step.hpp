#pragma once

#include "mini_gpt/adamw.hpp"
#include "mini_gpt/data_loader.hpp"

namespace mini_gpt {

struct UpdateMetrics {
    std::size_t positions = 0, real = 0, supervised = 0, microsteps = 0;
    std::size_t overflow_retries = 0;
    double loss = 0, norm_before = 0, norm_after = 0, clipping_factor = 1;
    double microbatch_seconds = 0, optimizer_seconds = 0, seconds = 0;
};

// An update is committed only after all microbatches have finite gradients.
// On FP16 overflow the same inputs are replayed at a lower scale (or in FP32).
UpdateMetrics train_update(GPT& model, AdamW& optimizer, std::span<const SequenceBatch> batches,
    double clipping, double& loss_scale, double effective_rate);

} // namespace mini_gpt
