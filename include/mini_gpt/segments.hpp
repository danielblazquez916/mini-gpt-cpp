#pragma once
#include <cstdint>
#include <span>
#include <stdexcept>

namespace mini_gpt {
// Row-local inclusive key index, also the origin of the positional embedding.
inline void validate_segments(std::span<const std::uint32_t> starts, std::size_t batch, std::size_t length) {
    if (starts.empty()) return;
    if (starts.size() != batch * length) throw std::invalid_argument("Invalid segment layout size");
    for (std::size_t row = 0; row < batch; ++row) {
        std::size_t start = 0;
        for (std::size_t time = 0; time < length; ++time) {
            const auto value = starts[row * length + time];
            if (value == time) start = time;
            if (value != start) throw std::invalid_argument("Invalid causal segment start");
        }
    }
}
}
