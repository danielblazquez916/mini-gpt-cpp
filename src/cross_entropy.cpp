#include "mini_gpt/cross_entropy.hpp"

#ifdef MINI_GPT_ENABLE_CUDA
#include "mini_gpt/cuda/backward.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace mini_gpt {

ShiftedTokens shift_tokens(std::span<const std::uint32_t> tokens) {
    if (tokens.size() < 2) {
        throw std::invalid_argument("At least two tokens are required for a shifted pair");
    }

    ShiftedTokens shifted;
    shifted.inputs.reserve(tokens.size() - 1);
    shifted.targets.reserve(tokens.size() - 1);
    shifted.inputs.insert(shifted.inputs.end(), tokens.begin(), tokens.end() - 1);
    shifted.targets.insert(shifted.targets.end(), tokens.begin() + 1, tokens.end());
    return shifted;
}

float cross_entropy(
    const Tensor& logits,
    std::span<const std::uint32_t> targets,
    std::span<const std::uint8_t> mask) {
    if (logits.rank() != 3) {
        throw std::invalid_argument("Logits must have shape [batch_size, seq_len, vocab_size]");
    }

    const std::size_t batch_size = logits.shape()[0];
    const std::size_t seq_len = logits.shape()[1];
    const std::size_t vocab_size = logits.shape()[2];
    const std::size_t positions = batch_size * seq_len;
    if (vocab_size == 0) {
        throw std::invalid_argument("Vocabulary size must be greater than zero");
    }
    if (targets.size() != positions) {
        throw std::invalid_argument("Target count must equal batch_size * seq_len");
    }
    if (!mask.empty() && mask.size() != positions) {
        throw std::invalid_argument("Mask size must equal batch_size * seq_len");
    }
    for (const std::uint8_t value : mask) {
        if (value > 1) {
            throw std::invalid_argument("Mask values must be either zero or one");
        }
    }

    const float* logit_data = logits.raw_data();
#ifdef MINI_GPT_ENABLE_CUDA
    std::size_t valid_positions = 0;
    for (std::size_t position = 0; position < positions; ++position) {
        if (!mask.empty() && mask[position] == 0) {
            continue;
        }
        if (targets[position] >= vocab_size) {
            throw std::out_of_range("Target token ID is outside the vocabulary");
        }
        ++valid_positions;
    }
    if (valid_positions == 0) {
        throw std::invalid_argument("Cross-Entropy requires at least one valid position");
    }
    const float loss = cuda::cross_entropy(
        logit_data,
        targets.data(),
        mask.empty() ? nullptr : mask.data(),
        nullptr,
        batch_size,
        seq_len,
        vocab_size,
        valid_positions);
    if (!std::isfinite(loss)) {
        throw std::invalid_argument("Logits must be finite at valid positions");
    }
    return loss;
#else
    double total_loss = 0.0;
    std::size_t valid_positions = 0;
    for (std::size_t position = 0; position < positions; ++position) {
        if (!mask.empty() && mask[position] == 0) {
            continue;
        }
        if (targets[position] >= vocab_size) {
            throw std::out_of_range("Target token ID is outside the vocabulary");
        }

        const std::size_t offset = position * vocab_size;
        double maximum = -std::numeric_limits<double>::infinity();
        for (std::size_t token = 0; token < vocab_size; ++token) {
            const float value = logit_data[offset + token];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Logits must be finite at valid positions");
            }
            maximum = std::max(maximum, static_cast<double>(value));
        }

        double exponential_sum = 0.0;
        for (std::size_t token = 0; token < vocab_size; ++token) {
            exponential_sum += std::exp(static_cast<double>(logit_data[offset + token]) - maximum);
        }
        // Subtract the target before adding log(sum): a huge common offset must cancel exactly.
        total_loss += std::log(exponential_sum) +
            (maximum - static_cast<double>(logit_data[offset + targets[position]]));
        ++valid_positions;
    }

    if (valid_positions == 0) {
        throw std::invalid_argument("Cross-Entropy requires at least one valid position");
    }
    return static_cast<float>(total_loss / static_cast<double>(valid_positions));
#endif
}

Tensor cross_entropy_backward(
    const Tensor& logits,
    std::span<const std::uint32_t> targets,
    std::span<const std::uint8_t> mask) {
    if (logits.rank() != 3) {
        throw std::invalid_argument("Logits must have shape [batch_size, seq_len, vocab_size]");
    }

    const std::size_t batch_size = logits.shape()[0];
    const std::size_t seq_len = logits.shape()[1];
    const std::size_t vocab_size = logits.shape()[2];
    const std::size_t positions = batch_size * seq_len;
    if (vocab_size == 0 || targets.size() != positions ||
        (!mask.empty() && mask.size() != positions)) {
        throw std::invalid_argument("Incompatible shapes in Cross-Entropy backward");
    }
    for (const std::uint8_t value : mask) {
        if (value > 1) {
            throw std::invalid_argument("Mask values must be either zero or one");
        }
    }

    std::size_t valid_positions = 0;
    for (std::size_t position = 0; position < positions; ++position) {
        if (mask.empty() || mask[position] != 0) {
            ++valid_positions;
        }
    }
    if (valid_positions == 0) {
        throw std::invalid_argument("Cross-Entropy requires at least one valid position");
    }

    Tensor gradient = Tensor::zeros(logits.shape());
    const float* logit_data = logits.raw_data();
    float* gradient_data = gradient.raw_data();
#ifdef MINI_GPT_ENABLE_CUDA
    for (std::size_t position = 0; position < positions; ++position) {
        if (!mask.empty() && mask[position] == 0) {
            continue;
        }
        if (targets[position] >= vocab_size) {
            throw std::out_of_range("Target token ID is outside the vocabulary");
        }
    }
    const float loss = cuda::cross_entropy(
        logit_data,
        targets.data(),
        mask.empty() ? nullptr : mask.data(),
        gradient_data,
        batch_size,
        seq_len,
        vocab_size,
        valid_positions);
    if (!std::isfinite(loss)) {
        throw std::invalid_argument("Logits must be finite at valid positions");
    }
    return gradient;
#else
    const double scale = 1.0 / static_cast<double>(valid_positions);
    for (std::size_t position = 0; position < positions; ++position) {
        if (!mask.empty() && mask[position] == 0) {
            continue;
        }
        if (targets[position] >= vocab_size) {
            throw std::out_of_range("Target token ID is outside the vocabulary");
        }

        const std::size_t offset = position * vocab_size;
        double maximum = -std::numeric_limits<double>::infinity();
        for (std::size_t token = 0; token < vocab_size; ++token) {
            const float value = logit_data[offset + token];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("Logits must be finite at valid positions");
            }
            maximum = std::max(maximum, static_cast<double>(value));
        }

        double denominator = 0.0;
        for (std::size_t token = 0; token < vocab_size; ++token) {
            denominator += std::exp(static_cast<double>(logit_data[offset + token]) - maximum);
        }
        for (std::size_t token = 0; token < vocab_size; ++token) {
            const double probability =
                std::exp(static_cast<double>(logit_data[offset + token]) - maximum) /
                denominator;
            const double target = token == targets[position] ? 1.0 : 0.0;
            gradient_data[offset + token] =
                static_cast<float>((probability - target) * scale);
        }
    }
    return gradient;
#endif
}

std::pair<float, Tensor> cross_entropy_training(
    const Tensor& logits, std::span<const std::uint32_t> targets,
    std::span<const std::uint8_t> mask, double multiplier) {
    if (!std::isfinite(multiplier) || multiplier <= 0)
        throw std::invalid_argument("Gradient multiplier must be finite and positive");
#ifdef MINI_GPT_ENABLE_CUDA
    if (logits.rank() != 3 || !logits.shape()[2] ||
        targets.size() != logits.shape()[0] * logits.shape()[1] ||
        (!mask.empty() && mask.size() != targets.size()))
        throw std::invalid_argument("Invalid training loss dimensions");
    const auto vocab = logits.shape()[2];
    std::size_t count = 0;
    for (std::size_t i = 0; i < targets.size(); ++i) {
        if (!mask.empty() && mask[i] > 1) throw std::invalid_argument("Non-binary mask");
        if (!mask.empty() && !mask[i]) continue;
        if (targets[i] >= vocab) throw std::out_of_range("Invalid target token");
        ++count;
    }
    if (!count) throw std::invalid_argument("Cross-Entropy requires at least one valid position");
    Tensor gradient = Tensor::zeros(logits.shape());
    const auto loss = cuda::cross_entropy(logits.raw_data(), targets.data(), mask.empty() ? nullptr : mask.data(),
        gradient.raw_data(), logits.shape()[0], logits.shape()[1], vocab, count, multiplier);
    if (!std::isfinite(loss)) throw std::overflow_error("Nonfinite logits at a supervised position");
#else
    const auto loss = cross_entropy(logits, targets, mask);
    Tensor gradient = cross_entropy_backward(logits, targets, mask);
    if (multiplier != 1)
        for (auto& value : gradient.data()) value = static_cast<float>(value * multiplier);
#endif
    return {loss, std::move(gradient)};
}

float perplexity(float loss) {
    if (!std::isfinite(loss) || loss < 0.0F) {
        throw std::invalid_argument("Perplexity requires a finite, non-negative loss");
    }
    return std::exp(loss);
}

}  // namespace mini_gpt
