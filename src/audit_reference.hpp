#ifndef MINI_GPT_AUDIT_REFERENCE_HPP
#define MINI_GPT_AUDIT_REFERENCE_HPP
#include "mini_gpt/tensor.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

// Diagnostic oracle: independent long-double log-sum-exp and derivatives.
// Does not call the production loss, softmax, backward, or CUDA helpers.
namespace mini_gpt::audit_reference {
struct Loss {
    double mean = 0;
    std::size_t count = 0;
    std::vector<double> positions;
    std::vector<double> gradient;
};
inline Loss cross_entropy(const Tensor& logits, std::span<const std::uint32_t> targets,
    std::span<const std::uint8_t> mask = {}, bool derivatives = false) {
    if (logits.rank() != 3 || logits.shape()[2] == 0) throw std::invalid_argument("Oracle shape");
    const auto vocab = logits.shape()[2];
    const auto rows = logits.size() / vocab;
    if (targets.size() != rows || (!mask.empty() && mask.size() != rows))
        throw std::invalid_argument("Oracle target/mask shape");
    const auto values = logits.data();
    Loss result;
    result.positions.resize(rows, 0);
    if (derivatives) result.gradient.resize(logits.size(), 0);
    long double total = 0;
    for (std::size_t row = 0; row < rows; ++row) {
        if (!mask.empty() && mask[row] == 0) continue;
        if (targets[row] >= vocab) throw std::out_of_range("Oracle target");
        long double maximum = -std::numeric_limits<long double>::infinity();
        for (std::size_t j = 0; j < vocab; ++j) {
            const auto value = values[row * vocab + j];
            if (!std::isfinite(value)) throw std::invalid_argument("Oracle nonfinite logit");
            maximum = std::max(maximum, static_cast<long double>(value));
        }
        long double sum = 0;
        for (std::size_t j = 0; j < vocab; ++j)
            sum += std::exp(static_cast<long double>(values[row * vocab + j]) - maximum);
        const auto nll = std::log(sum) + (maximum - values[row * vocab + targets[row]]);
        result.positions[row] = static_cast<double>(nll);
        total += nll;
        ++result.count;
        if (derivatives) {
            for (std::size_t j = 0; j < vocab; ++j) {
                const auto probability = std::exp(static_cast<long double>(values[row * vocab + j]) - maximum) / sum;
                result.gradient[row * vocab + j] = static_cast<double>(probability - (j == targets[row] ? 1 : 0));
            }
        }
    }
    if (result.count == 0) throw std::invalid_argument("Oracle no supervised targets");
    result.mean = static_cast<double>(total / result.count);
    for (auto& gradient : result.gradient) gradient /= result.count;
    return result;
}
}
#endif
