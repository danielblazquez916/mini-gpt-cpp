#include "mini_gpt/training_batch.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace mini_gpt {

SequenceBatch arrange_batch(SequenceBatch batch, BatchLayout layout) {
    if (layout == BatchLayout::padded) return batch;
    if (batch.row_lengths.size() != batch.batch_size || batch.row_lengths.empty())
        throw std::invalid_argument("Batch layout requires source window lengths");
    std::vector<std::size_t> order(batch.batch_size);
    std::iota(order.begin(), order.end(), 0);
    if (layout == BatchLayout::packed) {
        std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
            return batch.row_lengths[a] > batch.row_lengths[b];
        });
    }
    struct Placement { std::size_t source, row, offset; };
    std::vector<Placement> placements;
    SequenceBatch result;
    for (auto source : order) {
        const auto length = batch.row_lengths[source];
        if (!length || length > batch.seq_len) throw std::invalid_argument("Invalid window length");
        std::size_t row = result.row_lengths.size();
        if (layout == BatchLayout::packed) {
            for (std::size_t candidate = 0; candidate < result.row_lengths.size(); ++candidate) {
                if (result.row_lengths[candidate] + length <= batch.seq_len &&
                    (row == result.row_lengths.size() || result.row_lengths[candidate] > result.row_lengths[row]))
                    row = candidate;
            }
        }
        if (row == result.row_lengths.size()) result.row_lengths.push_back(0);
        placements.push_back({source, row, result.row_lengths[row]});
        result.row_lengths[row] += length;
    }
    result.batch_size = result.row_lengths.size();
    result.seq_len = *std::max_element(result.row_lengths.begin(), result.row_lengths.end());
    // An unfavorable packing can increase rectangular storage. Keep the
    // original independent rows in that case.
    const auto trimmed = *std::max_element(batch.row_lengths.begin(), batch.row_lengths.end());
    if (layout == BatchLayout::packed && result.batch_size * result.seq_len > batch.batch_size * trimmed)
        return arrange_batch(std::move(batch), BatchLayout::trimmed);
    const auto positions = result.batch_size * result.seq_len;
    result.inputs.resize(positions);
    result.targets.resize(positions);
    result.mask.resize(positions);
    result.real_tokens = batch.real_tokens;
    result.supervised_tokens = batch.supervised_tokens;
    if (layout == BatchLayout::packed && result.batch_size < batch.batch_size) {
        result.segment_starts.resize(positions);
        for (std::size_t row = 0; row < result.batch_size; ++row)
            for (std::size_t t = 0; t < result.seq_len; ++t)
                result.segment_starts[row * result.seq_len + t] = static_cast<std::uint32_t>(t);
    }
    for (const auto& place : placements) {
        const auto from = place.source * batch.seq_len;
        const auto to = place.row * result.seq_len + place.offset;
        const auto count = batch.row_lengths[place.source];
        std::copy_n(batch.inputs.begin() + from, count, result.inputs.begin() + to);
        std::copy_n(batch.targets.begin() + from, count, result.targets.begin() + to);
        std::copy_n(batch.mask.begin() + from, count, result.mask.begin() + to);
        if (!result.segment_starts.empty())
            std::fill_n(result.segment_starts.begin() + to, count, static_cast<std::uint32_t>(place.offset));
    }
    return result;
}

double LearningRateSchedule::rate(std::size_t completed) const {
    if (!std::isfinite(base) || !std::isfinite(minimum) || base < 0 || minimum < 0 || minimum > base)
        throw std::invalid_argument("Invalid learning rate schedule");
    if (completed < warmup)
        return std::lerp(minimum, base, static_cast<double>(completed + 1) / warmup);
    if (!decay) return base;
    const auto elapsed = completed - warmup;
    if (elapsed >= decay) return minimum;
    const double fraction = static_cast<double>(elapsed + 1) / decay;
    return minimum + (base - minimum) * (1 + std::cos(std::numbers::pi * fraction)) / 2;
}

} // namespace mini_gpt
