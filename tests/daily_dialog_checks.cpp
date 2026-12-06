#include "mini_gpt/adamw.hpp"
#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/training_batch.hpp"

#ifdef MINI_GPT_ENABLE_CUDA
#include "mini_gpt/cuda/engine.cuh"
#endif

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace {
using namespace mini_gpt;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct WordSpan {
    std::size_t begin, end, pieces = 0;
    bool accented = false;
};

std::vector<WordSpan> word_spans(std::string_view text) {
    std::vector<WordSpan> words;
    bool inside = false;
    for (std::size_t i = 0; i < text.size();) {
        const auto byte = static_cast<unsigned char>(text[i]);
        const std::size_t width = byte < 0x80 ? 1 : byte < 0xe0 ? 2 : byte < 0xf0 ? 3 : 4;
        const auto codepoint = text.substr(i, width);
        const bool accented = width == 2 && std::string_view("áéíóúüñÁÉÍÓÚÜÑ").find(codepoint) != std::string_view::npos;
        const bool word = accented || (width == 1 && std::isalnum(byte));
        if (word) {
            if (!inside) words.push_back({i, i});
            words.back().end = i + width;
            words.back().accented |= accented;
        }
        inside = word;
        i += width;
    }
    return words;
}

struct Counts {
    std::size_t conversations = 0, tokens = 0, text_tokens = 0, fit = 0, max_tokens = 0;
    std::size_t words = 0, fragmented = 0, accented = 0, accented_fragmented = 0, word_pieces = 0;
    Counts& operator+=(const Counts& other) {
        conversations += other.conversations;
        tokens += other.tokens;
        text_tokens += other.text_tokens;
        fit += other.fit;
        max_tokens = std::max(max_tokens, other.max_tokens);
        words += other.words;
        fragmented += other.fragmented;
        accented += other.accented;
        accented_fragmented += other.accented_fragmented;
        word_pieces += other.word_pieces;
        return *this;
    }
};

Counts count_tokens(const BPETokenizer& bpe, std::span<const Conversation> conversations) {
    Counts counts;
    counts.conversations = conversations.size();
    for (const auto& conversation : conversations) {
        const auto length = encode_conversation(bpe, conversation).ids.size();
        counts.tokens += length;
        counts.fit += length <= 256;
        counts.max_tokens = std::max(counts.max_tokens, length);
        for (const auto& message : conversation.messages) {
            const std::string text = " " + message.content + " ";
            auto words = word_spans(text);
            const auto ids = bpe.encode_text(text);
            counts.text_tokens += ids.size();
            std::size_t pos = 0, first_word = 0;
            for (auto id : ids) {
                const auto end = pos + bpe.token(id).size();
                while (first_word < words.size() && words[first_word].end <= pos) ++first_word;
                for (auto i = first_word; i < words.size() && words[i].begin < end; ++i) ++words[i].pieces;
                pos = end;
            }
            check(pos == text.size(), "BPE token lengths changed the original message");
            counts.words += words.size();
            for (const auto& word : words) {
                counts.word_pieces += word.pieces;
                counts.fragmented += word.pieces > 1;
                counts.accented += word.accented;
                counts.accented_fragmented += word.accented && word.pieces > 1;
            }
        }
    }
    return counts;
}

void report(std::string_view split, const BPETokenizer& bpe, const Counts& counts) {
    std::cout << std::fixed << std::setprecision(4)
        << "BPE " << bpe.vocab_size() << " split=" << split << " conversations=" << counts.conversations
        << " tokens=" << counts.tokens << " text_tokens=" << counts.text_tokens << " words=" << counts.words
        << " tokens_per_word=" << double(counts.text_tokens) / counts.words
        << " tokens_per_conversation=" << double(counts.tokens) / counts.conversations
        << " fits=" << counts.fit << " fit_percent=" << 100.0 * counts.fit / counts.conversations
        << " max=" << counts.max_tokens << " mean_word_pieces=" << double(counts.word_pieces) / counts.words
        << " fragmented=" << counts.fragmented << " accented=" << counts.accented
        << " accented_fragmented=" << counts.accented_fragmented << '\n';
}

void token_examples(std::span<const Conversation> conversations, const BPETokenizer& a, const BPETokenizer& b) {
    std::size_t shown = 0;
    for (const auto& conversation : conversations) {
        for (const auto& message : conversation.messages) {
            const std::string text = " " + message.content + " ";
            if (text.size() > 100 || !std::ranges::any_of(word_spans(text), &WordSpan::accented) ||
                a.encode_text(text).size() == b.encode_text(text).size()) continue;
            std::cout << "TEXT " << message.content << '\n';
            for (const auto* bpe : {&a, &b}) {
                std::cout << "PIECES " << bpe->vocab_size();
                for (auto id : bpe->encode_text(text)) {
                    const auto piece = bpe->token(id);
                    try {
                        static_cast<void>(utf8_codepoint_count(piece));
                        std::cout << ' ' << std::quoted(piece);
                    } catch (const std::invalid_argument&) {
                        std::cout << " bytes:";
                        for (unsigned char byte : piece) std::cout << std::hex << static_cast<unsigned>(byte) << std::dec << '.';
                    }
                }
                std::cout << '\n';
            }
            if (++shown == 4) return;
        }
    }
}

void check_supervision(const TokenizedConversation& encoded, const Conversation& source, bool assistant_only) {
    const auto count_id = [&](std::uint32_t id) { return static_cast<std::size_t>(std::ranges::count(encoded.ids, id)); };
    const auto assistant_turns = static_cast<std::size_t>(
        std::ranges::count(source.messages, MessageRole::assistant, &Message::role));
    check(count_id(BPETokenizer::user_id) == source.messages.size() - assistant_turns &&
        count_id(BPETokenizer::assistant_id) == assistant_turns &&
        count_id(BPETokenizer::eot_id) == source.messages.size() &&
        count_id(BPETokenizer::end_id) == 1, "Wrong conversation markers");
    bool assistant_body = false;
    for (std::size_t i = 0; i < encoded.ids.size(); ++i) {
        const auto id = encoded.ids[i];
        const bool role = id == BPETokenizer::user_id || id == BPETokenizer::assistant_id;
        if (role) assistant_body = id == BPETokenizer::assistant_id;
        check(encoded.supervision[i] == (!assistant_only || id == BPETokenizer::end_id || (!role && assistant_body)),
            "Incorrect assistant-only supervision");
        if (id == BPETokenizer::eot_id) assistant_body = false;
    }
}

void check_batches(const BPETokenizer& bpe, const ConversationDataset& dataset, bool assistant_only) {
    constexpr std::size_t accumulation = 8, microbatch = 4, context = 256;
    std::vector<TokenizedConversation> selected;
    for (const auto& conversation : dataset.training) {
        auto encoded = encode_conversation(bpe, conversation, assistant_only);
        check_supervision(encoded, conversation, assistant_only);
        if (encoded.ids.size() <= context / microbatch) selected.push_back(std::move(encoded));
        if (selected.size() == accumulation * microbatch) break;
    }
    check(selected.size() == accumulation * microbatch, "Not enough short dialogues");
    TextDataLoader loader(selected, {}, context, microbatch, 42, false);
    TextDataLoader big_loader(selected, {}, context, selected.size(), 42, false);
    const auto baseline = arrange_batch(*big_loader.next_batch(), BatchLayout::trimmed);
    std::vector<SequenceBatch> micros;
    std::size_t positions = 0, total = 0;
    while (auto raw = loader.next_batch()) {
        auto packed = arrange_batch(std::move(*raw), BatchLayout::packed);
        check(packed.batch_size == 1 && !packed.segment_starts.empty(), "Expected four short dialogues in one packed row");
        for (std::size_t r = 0; r < packed.batch_size; ++r) {
            for (std::size_t p = 0; p < packed.row_lengths[r]; ++p) {
                const auto at = r * packed.seq_len + p;
                const bool end = p + 1 == packed.row_lengths[r] || packed.segment_starts[at + 1] != packed.segment_starts[at];
                check(packed.targets[at] == (end ? BPETokenizer::end_id : packed.inputs[at + 1]), "Packed segment target mismatch");
                if (end) check(packed.mask[at] == 1, "Packed END target lost");
            }
        }
        positions += packed.inputs.size();
        total += packed.supervised_tokens;
        micros.push_back(std::move(packed));
    }
    check(micros.size() == accumulation && total == baseline.supervised_tokens &&
        positions < microbatch * context * accumulation, "Packing or accumulation counter mismatch");
#ifdef MINI_GPT_ENABLE_CUDA
    cuda::set_engine(cuda::Engine::reference);
#endif
    // Numerical fixture only, with no optimizer or parameter updates.
    GPT reference(bpe.vocab_size(), 16, 2, 1, 32, context, 42);
    GPT packed_model(bpe.vocab_size(), 16, 2, 1, 32, context, 42);
    const double reference_loss = reference.backward(baseline.inputs, baseline.batch_size, baseline.seq_len,
        baseline.targets, baseline.mask);
#ifdef MINI_GPT_ENABLE_CUDA
    cuda::set_engine(cuda::Engine::fp32);
#endif
    double loss = 0, weight_sum = 0;
    for (const auto& batch : micros) {
        const auto weight = double(batch.supervised_tokens) / total;
        loss += weight * packed_model.backward(batch.inputs, batch.batch_size, batch.seq_len,
            batch.targets, batch.mask, batch.segment_starts, weight);
        weight_sum += weight;
    }
#ifdef MINI_GPT_ENABLE_CUDA
    cuda::synchronize();
#endif
    const auto a = gpt_parameters(reference), b = gpt_parameters(packed_model);
    double max_error = 0;
    for (std::size_t p = 0; p < a.size(); ++p) {
        const auto ga = std::as_const(*a[p].gradient).data(), gb = std::as_const(*b[p].gradient).data();
        check(std::ranges::equal(std::as_const(*a[p].parameter).data(), std::as_const(*b[p].parameter).data()),
            "Numerical fixture modified a parameter");
        for (std::size_t i = 0; i < ga.size(); ++i) {
            check(std::isfinite(ga[i]) && std::isfinite(gb[i]), "Nonfinite gradient");
            max_error = std::max(max_error, std::abs(double(ga[i]) - gb[i]));
        }
    }
    check(std::abs(weight_sum - 1) < 1e-12 && std::abs(reference_loss - loss) < 3e-5 && max_error < 3e-5 &&
        gradient_global_norm(b) > 0, "Packed accumulated gradients differ from the unpacked batch");
    std::cout << std::scientific << "CHECK vocab=" << bpe.vocab_size() << " assistant_only=" << assistant_only
        << " microsteps=" << micros.size() << " targets=" << total << " packed_positions=" << positions
        << " loss_delta=" << std::abs(reference_loss - loss) << " max_gradient_delta=" << max_error << '\n';
}

void report_alia_lengths(std::string_view split, std::vector<std::size_t>& lengths) {
    check(!lengths.empty(), "Empty ALIA split");
    std::sort(lengths.begin(), lengths.end());
    const auto at = [&](std::size_t p) { return lengths[(lengths.size() * p + 99) / 100 - 1]; };
    const auto tokens = std::accumulate(lengths.begin(), lengths.end(), std::size_t{0});
    const auto fits = std::upper_bound(lengths.begin(), lengths.end(), 256) - lengths.begin();
    std::cout << std::fixed << std::setprecision(4) << "ALIA BPE split=" << split << " chats=" << lengths.size()
        << " tokens=" << tokens << " mean=" << double(tokens) / lengths.size()
        << " p50=" << at(50) << " p90=" << at(90) << " p95=" << at(95) << " p99=" << at(99)
        << " max=" << lengths.back() << " fits=" << fits << " fit_percent=" << 100.0 * fits / lengths.size() << '\n';
}

std::string normalize_alia_check(std::string_view text) {
    std::istringstream words{std::string(text)};
    std::string result, word;
    while (words >> word) {
        if (!result.empty()) result += ' ';
        for (unsigned char c : word) result += static_cast<char>(c < 128 ? std::tolower(c) : c);
    }
    return result;
}

void verify_alia(const char* corpus, const char* bpe_path) {
    const auto input = dataset_input({"check", "--format", "parquet", "--dataset-schema", "alia-sft"}, corpus);
    const auto dataset = load_conversation_dataset(input.options);
    print_dataset_stats(std::cout, dataset);
    const auto tokenizer = BPETokenizer::load(bpe_path);
    check(tokenizer.vocab_size() == 8192, "ALIA vocabulary must have 8,192 entries");
    std::unordered_set<std::string> first_prompts;
    std::unordered_map<std::string, DatasetSplit> group_splits, turn_splits;
    std::vector<std::size_t> all_lengths;
    for (const auto& [name, records] : {std::pair{"train", &dataset.training},
            {"validation", &dataset.validation}, {"test", &dataset.test}}) {
        std::vector<std::size_t> lengths;
        std::vector<TokenizedConversation> encoded_records;
        encoded_records.reserve(records->size());
        std::size_t expected_targets = 0;
        for (const auto& conversation : *records) {
            const auto [group, inserted] = group_splits.emplace(conversation.group_id, conversation.split);
            check(inserted || group->second == conversation.split, "ALIA group leak");
            bool first = true;
            for (const auto& message : conversation.messages) {
                if (message.role == MessageRole::system) continue;
                const auto normalized = normalize_alia_check(message.content);
                if (first && message.role == MessageRole::user) {
                    check(first_prompts.insert(content_fingerprint(normalized)).second, "ALIA first prompt repeated");
                    first = false;
                }
                if (normalized.size() < 48) continue;
                const auto [owner, fresh] = turn_splits.emplace(content_fingerprint(normalized), conversation.split);
                check(fresh || owner->second == conversation.split, "ALIA shared substantive turn leaks");
            }
            auto encoded = encode_conversation(tokenizer, conversation, false);
            lengths.push_back(encoded.ids.size());
            expected_targets += encoded.ids.size() - 1;
            encoded_records.push_back(std::move(encoded));
        }
        const TextDataLoader loader(std::move(encoded_records), {}, 256, 4, 42, false);
        std::size_t targets = 0;
        for (std::size_t i = 0; i < loader.training_sample_count(); ++i)
            targets += loader.training_window_stats(i).supervised;
        check(targets == expected_targets && loader.training_dropped_tokens() == 0,
            "ALIA windows lost or repeated next-token targets");
        std::cout << "ALIA windows split=" << name << " count=" << loader.training_sample_count()
            << " targets=" << targets << '\n';
        all_lengths.insert(all_lengths.end(), lengths.begin(), lengths.end());
        report_alia_lengths(name, lengths);
    }
    std::cout << "ALIA overlap unique_initial=" << first_prompts.size() << " substantive_turns=" << turn_splits.size()
        << " cross_split=0\n";
    report_alia_lengths("all", all_lengths);
    for (bool assistant_only : {false, true}) check_batches(tokenizer, dataset, assistant_only);
}
}

int main(int argc, char** argv) try {
    if (argc == 4 && std::string_view(argv[1]) == "--alia") {
        verify_alia(argv[2], argv[3]);
        return 0;
    }
    if (argc != 6)
        throw std::invalid_argument("daily_dialog_checks TRAIN VALIDATION TEST BPE4096 BPE8192 or --alia CORPUS BPE");
    ConversationDatasetOptions options;
    options.corpus = argv[1];
    options.validation_corpus = argv[2];
    options.test_corpus = argv[3];
    options.reader.dataset_schema = "dailydialog-es";
    const auto dataset = load_conversation_dataset(options);
    print_dataset_stats(std::cout, dataset);
    const auto a = BPETokenizer::load(argv[4]), b = BPETokenizer::load(argv[5]);
    for (const auto* tokenizer : {&a, &b}) {
        Counts total;
        for (const auto& [name, split] : {std::pair{"train", &dataset.training}, {"validation", &dataset.validation}, {"test", &dataset.test}}) {
            const auto counts = count_tokens(*tokenizer, *split);
            total += counts;
            report(name, *tokenizer, counts);
        }
        report("all", *tokenizer, total);
        for (bool assistant_only : {false, true}) check_batches(*tokenizer, dataset, assistant_only);
    }
    token_examples(dataset.validation, a, b);
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
