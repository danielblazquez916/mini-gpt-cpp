#ifndef MINI_GPT_DATA_LOADER_HPP
#define MINI_GPT_DATA_LOADER_HPP

#include "mini_gpt/bpe_tokenizer.hpp"
#include "mini_gpt/conversation.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace mini_gpt {

struct CorpusSplit {
    std::string training;
    std::string validation;
};

struct DataLoaderState {
    std::vector<std::size_t> training_order;
    std::vector<std::size_t> validation_order;
    std::size_t training_cursor = 0;
    std::size_t validation_cursor = 0;
    std::string generator_state;
    bool operator==(const DataLoaderState&) const = default;
};

struct SequenceBatch {
    std::vector<std::uint32_t> inputs;
    std::vector<std::uint32_t> targets;
    std::vector<std::uint8_t> mask;
    std::size_t batch_size = 0;
    std::size_t seq_len = 0;
    std::size_t real_tokens = 0;
    std::size_t supervised_tokens = 0;
    std::vector<std::size_t> row_lengths;
    std::vector<std::uint32_t> segment_starts;
};

[[nodiscard]] std::size_t utf8_codepoint_count(std::string_view text);
[[nodiscard]] CorpusSplit split_corpus_utf8(std::string_view text, double validation_ratio = 0.1);
[[nodiscard]] std::string read_utf8_file(const std::filesystem::path& path);

class TextDataLoader {
public:
    struct ValidationWindow {
        std::size_t document, input_start, first_target, length;
        bool operator==(const ValidationWindow&) const = default;
    };
    TextDataLoader(
        const BPETokenizer& tokenizer,
        std::string_view training_text,
        std::string_view validation_text,
        std::size_t seq_len = 128,
        std::size_t batch_size = 2,
        std::uint32_t seed = 42,
        bool shuffle_training = true);

    TextDataLoader(
        std::vector<TokenizedConversation> training,
        std::vector<TokenizedConversation> validation,
        std::size_t seq_len = 128,
        std::size_t batch_size = 2,
        std::uint32_t seed = 42,
        bool shuffle_training = true,
        std::optional<std::size_t> overlap = {},
        std::size_t length_bucket = 0);

    void reset_epoch();
    void reset_validation();
    [[nodiscard]] std::optional<SequenceBatch> next_batch();
    [[nodiscard]] std::optional<SequenceBatch> next_validation_batch();
    // Read selected validation windows without consuming either sampler or its RNG.
    [[nodiscard]] SequenceBatch validation_batch(std::span<const std::size_t> indices) const;
    [[nodiscard]] ValidationWindow validation_window(std::size_t index) const;
    [[nodiscard]] std::span<const std::size_t> validation_order() const noexcept;
    [[nodiscard]] std::size_t validation_document_count() const noexcept;

    [[nodiscard]] DataLoaderState state() const;
    void restore_state(const DataLoaderState& state);

    struct WindowStats { std::size_t document, real, supervised; };
    [[nodiscard]] WindowStats training_window_stats(std::size_t index) const;
    [[nodiscard]] SequenceBatch training_batch(std::span<const std::size_t> indices) const;
    [[nodiscard]] std::size_t training_sample_count() const noexcept;
    [[nodiscard]] std::size_t validation_sample_count() const noexcept;
    [[nodiscard]] std::size_t training_token_count() const noexcept;
    [[nodiscard]] std::size_t validation_token_count() const noexcept;
    [[nodiscard]] std::size_t training_dropped_tokens() const noexcept;
    [[nodiscard]] std::size_t validation_dropped_tokens() const noexcept;
    [[nodiscard]] std::size_t seq_len() const noexcept;
    [[nodiscard]] std::size_t batch_size() const noexcept;

private:
    struct Sequence {
        std::size_t offset;
        std::size_t length;
        std::size_t target_begin = 0;
    };

    [[nodiscard]] std::vector<Sequence> make_sequences(
        const std::vector<std::uint32_t>& tokens,
        std::size_t& dropped_tokens) const;
    [[nodiscard]] std::optional<SequenceBatch> make_batch(
        const std::vector<Sequence>& sequences,
        const std::vector<std::uint32_t>& tokens,
        const std::vector<std::uint8_t>& supervision,
        std::span<const std::size_t> order,
        std::size_t& cursor) const;
    void append_conversations(std::span<const TokenizedConversation> conversations,
        std::vector<std::uint32_t>& tokens, std::vector<std::uint8_t>& supervision,
        std::vector<Sequence>& sequences,
        std::vector<std::size_t>* document_indices = nullptr,
        std::vector<std::size_t>* document_offsets = nullptr) const;

    std::size_t seq_len_;
    std::size_t batch_size_;
    std::size_t window_overlap_ = 0;
    std::size_t length_bucket_ = 0;
    std::vector<std::uint32_t> training_tokens_;
    std::vector<std::uint32_t> validation_tokens_;
    std::vector<std::uint8_t> training_supervision_;
    std::vector<std::uint8_t> validation_supervision_;
    std::vector<Sequence> training_sequences_;
    std::vector<Sequence> validation_sequences_;
    std::vector<std::size_t> training_documents_, validation_documents_, validation_document_offsets_;
    std::vector<std::size_t> training_order_;
    std::vector<std::size_t> validation_order_;
    std::size_t training_cursor_ = 0;
    std::size_t validation_cursor_ = 0;
    std::size_t training_dropped_tokens_ = 0;
    std::size_t validation_dropped_tokens_ = 0;
    bool shuffle_training_ = true;
    std::mt19937 generator_;
};

}  // namespace mini_gpt

#endif
