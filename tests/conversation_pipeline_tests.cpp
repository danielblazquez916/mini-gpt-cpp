#include "mini_gpt/conversation.hpp"
#include "mini_gpt/data_loader.hpp"
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>

namespace {
using namespace mini_gpt;
void check(bool condition) { if (!condition) throw std::runtime_error("Check failed"); }
template<class F> void rejects(F function) {
    try { function(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected rejection");
}
struct Fixture {
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("mini_gpt_pipeline_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() { check(std::filesystem::create_directory(directory)); }
    ~Fixture() { std::error_code error; std::filesystem::remove_all(directory, error); }
    auto write(const std::string& name, const std::string& content) {
        auto path = directory / name; std::ofstream out(path, std::ios::binary); out << content; return path;
    }
};
std::string row(int index, const std::string& split = {}) {
    return "{\"id\":\"" + std::to_string(index) + "\",\"messages\":[{\"role\":\"user\",\"content\":\"question " +
        std::to_string(index) + "\"},{\"role\":\"assistant\",\"content\":\"answer\"}]" +
        (split.empty() ? "" : ",\"metadata\":{\"split\":\"" + split + "\"}") + "}\n";
}
std::set<std::string> ids(const std::vector<Conversation>& conversations) {
    std::set<std::string> result; for (const auto& conversation : conversations) result.insert(conversation.id); return result;
}
void split_tests() {
    Fixture f;
    std::string rows;
    for (int i = 0; i < 30; ++i) rows += row(i);
    ConversationDatasetOptions options;
    options.corpus = f.write("random.jsonl", rows + row(0));
    options.validation_ratio = 0.2; options.test_ratio = 0.1;
    auto first = load_conversation_dataset(options);
    auto second = load_conversation_dataset(options);
    check(first.training.size() == 21 && first.validation.size() == 6 && first.test.size() == 3);
    check(first.stats.duplicates == 1 && ids(first.training) == ids(second.training));
    options.split_seed = 123;
    check(ids(first.validation) != ids(load_conversation_dataset(options).validation));
    options.corpus = f.directory;
    f.write("train-0.jsonl", row(100, "train"));
    f.write("validation-0.jsonl", row(101, "validation"));
    f.write("test-0.jsonl", row(102, "test"));
    auto official = load_conversation_dataset(options);
    check(official.training.size() == 1 && official.validation[0].id == "101" && official.test[0].id == "102");
    f.write("test-0.jsonl", row(100, "test"));
    rejects([&] { load_conversation_dataset(options); });
    f.write("test-0.jsonl", row(102, "train"));
    rejects([&] { load_conversation_dataset(options); });
    options.corpus = f.write("mixed.jsonl", row(1, "train") + row(2));
    rejects([&] { load_conversation_dataset(options); });
    std::cout << "[PASS] official/generated splits, duplicates, conflicts and leakage\n";
}
void template_tests() {
    Conversation conversation{"one", {{MessageRole::system, "help"}, {MessageRole::user, "hola"},
        {MessageRole::assistant, "si"}}, DatasetSplit::training};
    BPETokenizer tokenizer(290);
    tokenizer.train_segments(conversation_text_segments(std::span(&conversation, 1)));
    const auto encoded = encode_conversation(tokenizer, conversation, true);
    const auto prompt = encode_chat_turn(tokenizer, "hola", "help");
    check(std::equal(prompt.begin(), prompt.end(), encoded.ids.begin()));
    check(tokenizer.decode(encoded.ids) ==
        "<|user|> [system]\nhelp <|eot|>\n<|user|> hola <|eot|>\n<|assistant|> si <|eot|>\n<|end|>");
    for (std::size_t i = 0; i < prompt.size(); ++i) check(encoded.supervision[i] == 0);
    check(encoded.ids.back() == BPETokenizer::end_id && encoded.supervision.back() == 1);
    std::size_t eot = 0;
    for (std::size_t i = 0; i < encoded.ids.size(); ++i) {
        if (encoded.ids[i] == BPETokenizer::eot_id) check(encoded.supervision[i] == (++eot == 3 ? 1 : 0));
    }
    const std::string literal = "<|user|><|assistant|><|eot|><|end|>";
    tokenizer.train_segments(std::vector<std::string>{literal, literal});
    const auto ordinary = tokenizer.encode_text(literal);
    check(tokenizer.decode(ordinary) == literal);
    for (const auto id : ordinary) check(id < 256 || id >= 260);
    conversation.messages[1].content = literal;
    const auto escaped = encode_conversation(tokenizer, conversation);
    check(std::count(escaped.ids.begin(), escaped.ids.end(), BPETokenizer::end_id) == 1);
    check(std::count(escaped.ids.begin(), escaped.ids.end(), BPETokenizer::assistant_id) == 1);
    BPETokenizer training_only(265);
    training_only.train_segments(std::vector<std::string>{"aaaaaa", "aaaaaa"});
    for (const auto& token : training_only.vocabulary()) check(token != "zz");
    BPETokenizer same(265);
    same.train_segments(std::vector<std::string>{"aaaaaa", "aaaaaa"});
    check(training_only.merges() == same.merges());
    std::cout << "[PASS] template parity, system context, target masks and literal control strings\n";
}
void loader_tests() {
    TokenizedConversation first, second;
    for (std::uint32_t i = 1; i <= 23; ++i) { first.ids.push_back(i); first.supervision.push_back(1); }
    for (std::uint32_t i = 101; i <= 107; ++i) { second.ids.push_back(i); second.supervision.push_back(1); }
    TextDataLoader loader({first, second}, {}, 6, 2, 42, false);
    std::vector<std::uint32_t> targets;
    while (const auto batch = loader.next_batch()) {
        std::size_t supervised = 0;
        for (std::size_t sample = 0; sample < batch->batch_size; ++sample) {
            const bool low = batch->inputs[sample * batch->seq_len] < 100;
            for (std::size_t p = 0; p < batch->seq_len; ++p) {
                const auto i = sample * batch->seq_len + p;
                if (batch->inputs[i] == 0) { check(batch->mask[i] == 0); continue; }
                check((batch->inputs[i] < 100) == low && (batch->targets[i] < 100) == low);
                if (batch->mask[i]) { targets.push_back(batch->targets[i]); ++supervised; }
            }
        }
        check(supervised == batch->supervised_tokens && supervised > 0);
    }
    std::vector<std::uint32_t> expected;
    for (std::uint32_t i = 2; i <= 23; ++i) expected.push_back(i);
    for (std::uint32_t i = 102; i <= 107; ++i) expected.push_back(i);
    check(targets == expected);
    first.supervision.assign(first.ids.size(), 0);
    first.supervision.back() = 1;
    TextDataLoader masked({first}, {}, 4, 1, 42, false);
    check(masked.training_sample_count() == 1);
    const auto batch = masked.next_batch();
    check(batch->supervised_tokens == 1 && batch->targets[batch->real_tokens - 1] == 23);
    const auto state = masked.state();
    TextDataLoader restored({first}, {}, 4, 1, 999, false);
    restored.restore_state(state); check(!restored.next_batch());
    TextDataLoader unit({second}, {}, 1, 1, 42, false);
    std::size_t count = 0; while (unit.next_batch()) ++count; check(count == 6);
    Fixture f;
    check(content_fingerprint("abc") == "e71fa2190541574b");
    check(file_fingerprint(f.write("hash.txt", "abc")) == content_fingerprint("abc"));
    std::cout << "[PASS] isolated windows, target coverage, masks, padding, state and fingerprints\n";
}
}
int main() {
    try { split_tests(); template_tests(); loader_tests(); return 0; }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
