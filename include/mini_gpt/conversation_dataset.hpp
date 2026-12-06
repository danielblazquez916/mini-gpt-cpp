#ifndef MINI_GPT_CONVERSATION_DATASET_HPP
#define MINI_GPT_CONVERSATION_DATASET_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace mini_gpt {

enum class MessageRole { system, user, assistant };
enum class DatasetSplit { unspecified, training, validation, test };

struct Message {
    MessageRole role;
    std::string content;
    bool operator==(const Message&) const = default;
};

struct Conversation {
    std::string id;
    std::vector<Message> messages;
    DatasetSplit split = DatasetSplit::unspecified;
    std::string group_id; // Optional atomic split unit (OASST2 tree).
    std::vector<std::string> message_ids; // Ordered root-to-answer provenance.
};

// Paths use dot-separated object keys. Role aliases are explicit, never guessed.
struct ConversationSchema {
    std::string records_key;
    std::string messages_key = "messages";
    std::string role_key = "role";
    std::string content_key = "content";
    std::string id_key = "id";
    std::string split_key = "metadata.split";
    std::map<std::string, MessageRole> roles = {
        {"system", MessageRole::system}, {"user", MessageRole::user},
        {"assistant", MessageRole::assistant}};
};

struct DatasetReadOptions {
    std::string format = "auto";
    ConversationSchema schema;
    bool skip_invalid = false;
    std::size_t max_record_bytes = 16 * 1024 * 1024;
    std::size_t max_records = 0; // Per file; 0 reads everything.
    std::string dataset_schema = "flat";
    std::string language;
};

struct DatasetReadStats {
    std::size_t accepted = 0;
    std::size_t rejected = 0;
    std::size_t duplicates = 0;
    std::vector<std::string> diagnostics; // Bounded to the first 20 errors.
    std::size_t trees = 0, usable_trees = 0, nodes = 0;
    std::size_t language_pruned = 0, quality_pruned = 0;
    std::map<std::string, std::size_t> languages;
};

struct DailyDialogSplitStats {
    std::size_t rows = 0, chains = 0, odd_endings = 0;
    std::size_t missing_translations = 0, truncated_chains = 0, unusable_chains = 0;
    std::size_t duplicates_within = 0, duplicates_across = 0, turns_kept = 0;
};
struct AliaReadStats {
    std::size_t shards = 0, source_rows = 0, spanish_rows = 0, labelled_math = 0, other_tasks = 0;
    std::size_t matching_rows = 0, residual_math = 0, prompt_duplicates = 0, groups = 0;
    std::size_t user_turns = 0, assistant_turns = 0, unique_questions = 0, unique_answers = 0, multi_turn = 0;
    std::map<std::string, std::size_t> tasks, topics, sources;
};

// JSONL: one record at a time. JSON: root array, single record, or records_key array.
// A malformed JSON container is fatal: recovering its record boundaries is unsafe.
DatasetReadStats read_conversations(
    const std::filesystem::path& path,
    const DatasetReadOptions& options,
    const std::function<void(Conversation&&)>& consume);

void validate_conversation(const Conversation& conversation);

struct ConversationDataset {
    std::string fingerprint;
    std::vector<Conversation> training;
    std::vector<Conversation> validation;
    std::vector<Conversation> test;
    DatasetReadStats stats;
    std::array<DailyDialogSplitStats, 3> daily_dialog;
    AliaReadStats alia;
};

struct ConversationDatasetOptions {
    std::filesystem::path corpus;
    std::filesystem::path validation_corpus;
    std::filesystem::path test_corpus;
    DatasetReadOptions reader;
    double validation_ratio = 0.1;
    double test_ratio = 0.0;
    std::uint32_t split_seed = 42;
};

// Directory inputs discover train*, validation*, test* JSON/JSONL shards (also data/).
// Official file/row splits take precedence; unlabelled corpora split by whole conversation.
ConversationDataset load_conversation_dataset(const ConversationDatasetOptions& options);

} // namespace mini_gpt
#endif
