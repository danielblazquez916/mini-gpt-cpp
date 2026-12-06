#pragma once

#include "mini_gpt/data_loader.hpp"
#include <span>

namespace mini_gpt {

enum class BatchLayout { padded, trimmed, packed };

// Uses the existing sampled windows. Packing resets positions per segment and
// copies the original next-token targets, including each document's final END.
SequenceBatch arrange_batch(SequenceBatch batch, BatchLayout layout);

struct LearningRateSchedule {
    double base = 0;
    double minimum = 0;
    std::size_t warmup = 0;
    std::size_t decay = 0; // Number of updates after warmup, or zero for a plateau.
    double rate(std::size_t completed) const;
};

} // namespace mini_gpt
