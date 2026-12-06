#include "mini_gpt/conversation_dataset.hpp"
#include "mini_gpt/parquet_dataset.hpp"
#include "mini_gpt/data_loader.hpp"
#include "mini_gpt/conversation.hpp"
#include "json_reader.hpp"
#include "oasst2_reader.hpp"

#include <algorithm>
#include <fstream>
#include <cmath>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>

namespace mini_gpt {
namespace {
using detail::JsonReader;
using detail::JsonValue;

const std::string& required_string(const JsonValue& value, const std::string& path) {
    const auto* item = value.path(path);
    if (item == nullptr || item->kind != JsonValue::Kind::string)
        throw std::invalid_argument("Missing/non-string field: " + path);
    return item->text;
}
Conversation convert_record(const JsonValue& value, const ConversationSchema& schema) {
    if (value.kind != JsonValue::Kind::object) throw std::invalid_argument("Record must be an object");
    Conversation result;
    if (const auto* id = value.path(schema.id_key)) {
        if (id->kind != JsonValue::Kind::string && id->kind != JsonValue::Kind::number)
            throw std::invalid_argument("Conversation id must be a string or number");
        result.id = id->text;
    }
    if (const auto* split = value.path(schema.split_key)) {
        if (split->kind != JsonValue::Kind::string) throw std::invalid_argument("Split must be a string");
        if (split->text == "train" || split->text == "training") result.split = DatasetSplit::training;
        else if (split->text == "validation" || split->text == "val" || split->text == "dev")
            result.split = DatasetSplit::validation;
        else if (split->text == "test") result.split = DatasetSplit::test;
        else throw std::invalid_argument("Unknown split: " + split->text);
    }
    const auto* messages = value.path(schema.messages_key);
    if (messages == nullptr || messages->kind != JsonValue::Kind::array)
        throw std::invalid_argument("Missing messages array: " + schema.messages_key);
    for (const auto& item : messages->array) {
        const auto& role = required_string(item, schema.role_key);
        const auto found = schema.roles.find(role);
        if (found == schema.roles.end()) throw std::invalid_argument("Unknown message role: " + role);
        result.messages.push_back({found->second, required_string(item, schema.content_key)});
    }
    validate_conversation(result);
    return result;
}
void consume_bom(std::istream& stream) {
    if (stream.peek() != 0xef) return;
    stream.get();
    if (stream.get() != 0xbb || stream.get() != 0xbf) throw std::invalid_argument("Invalid UTF-8 BOM");
}
}

void validate_conversation(const Conversation& conversation) {
    bool saw_user = false;
    MessageRole previous = MessageRole::system;
    for (const auto& message : conversation.messages) {
        static_cast<void>(utf8_codepoint_count(message.content));
        if (message.content.empty()) throw std::invalid_argument("Empty message content");
        if (message.role == MessageRole::system) {
            if (saw_user) throw std::invalid_argument("System messages must precede user turns");
        } else if (message.role == MessageRole::user) {
            if (saw_user && previous != MessageRole::assistant)
                throw std::invalid_argument("Expected assistant after user");
            saw_user = true;
        } else if (!saw_user || previous != MessageRole::user) {
            throw std::invalid_argument("Assistant must follow a user message");
        }
        previous = message.role;
    }
    if (!saw_user || previous != MessageRole::assistant)
        throw std::invalid_argument("Incomplete conversation: final assistant response required");
}

DatasetReadStats read_conversations(
    const std::filesystem::path& path, const DatasetReadOptions& options,
    const std::function<void(Conversation&&)>& consume) {
    if (options.max_record_bytes == 0) throw std::invalid_argument("max-record-bytes must be positive");
    if(options.dataset_schema!="flat" && options.dataset_schema!="oasst2")
        throw std::invalid_argument("Unknown dataset schema");
    if(options.dataset_schema=="oasst2" && options.language.empty())
        throw std::invalid_argument("OASST2 requires --language");
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot open dataset: " + path.string());
    consume_bom(stream);
    DatasetReadStats stats;
    std::size_t record = 0;
    const auto report = [&](const std::exception& error) {
        const auto message = path.string() + ": record " + std::to_string(record) + ": " + error.what();
        if (!options.skip_invalid) throw std::invalid_argument(message);
        ++stats.rejected;
        if (stats.diagnostics.size() < 20) stats.diagnostics.push_back(message);
    };
    const auto accept = [&](const JsonValue& value) {
        if(options.dataset_schema=="oasst2") {
            std::vector<Conversation> paths;
            try {paths=detail::oasst2_conversations(value,options.language,stats);}
            catch(const std::invalid_argument& error){report(error);return;}
            for(auto& path:paths){consume(std::move(path));++stats.accepted;}
            return;
        }
        std::optional<Conversation> conversation;
        try { conversation = convert_record(value, options.schema); }
        catch (const std::invalid_argument& error) { report(error); return; }
        consume(std::move(*conversation));
        ++stats.accepted;
    };
    const auto limited = [&]() { return options.max_records != 0 && record >= options.max_records; };
    const auto extension = options.format == "auto" ? path.extension().string() : "." + options.format;
    if (extension == ".jsonl" || extension == ".ndjson") {
        while (stream.peek() != EOF && !limited()) {
            std::string line;
            bool oversized = false;
            for (int c; (c = stream.get()) != EOF && c != '\n';) {
                if (line.size() < options.max_record_bytes) line += static_cast<char>(c);
                else oversized = true;
            }
            if (line.find_first_not_of(" \r\t") == std::string::npos && !oversized) continue;
            ++record;
            std::optional<JsonValue> value;
            try {
                if (oversized) throw std::invalid_argument("JSONL record exceeds max-record-bytes");
                std::istringstream input(line);
                JsonReader reader(input, options.max_record_bytes);
                value = reader.value();
                if (reader.peek() != EOF) throw std::invalid_argument("Trailing JSONL data");
            } catch (const std::invalid_argument& error) { report(error); continue; }
            accept(*value);
        }
    } else if (extension == ".json") {
        JsonReader reader(stream, options.max_record_bytes);
        const auto array = [&]() {
            reader.expect('[');
            if (reader.take(']')) return;
            do {
                if (limited()) return;
                reader.reset_limit();
                const auto value = reader.value(); // Syntax errors in a JSON container are fatal.
                ++record;
                accept(value);
            } while (reader.take(','));
            reader.expect(']');
        };
        if (!options.schema.records_key.empty()) {
            reader.expect('{');
            bool found = false;
            std::set<std::string> keys;
            if (!reader.take('}')) {
                do {
                    reader.reset_limit();
                    const auto key = reader.value();
                    if (key.kind != JsonValue::Kind::string || !keys.insert(key.text).second)
                        throw std::invalid_argument("Invalid/duplicate JSON container key");
                    reader.expect(':');
                    if (key.text == options.schema.records_key) { found = true; array(); }
                    else static_cast<void>(reader.value());
                    if (limited()) return stats;
                } while (reader.take(','));
                reader.expect('}');
            }
            if (!found) throw std::invalid_argument("Missing records-key array");
        } else if (reader.peek() == '[') array();
        else { ++record; accept(reader.value()); }
        if (!limited() && reader.peek() != EOF) throw std::invalid_argument("Trailing JSON data");
    } else throw std::invalid_argument("Dataset must use .json, .jsonl or .ndjson extension");
    if (stream.bad()) throw std::runtime_error("Dataset read failed: " + path.string());
    return stats;
}
ConversationDataset load_conversation_dataset(const ConversationDatasetOptions& options) {
    if (options.reader.dataset_schema == "dailydialog-es") return load_daily_dialog_parquet(options);
    if (options.reader.dataset_schema == "alia-sft") return load_alia_parquet(options);
    if (!std::isfinite(options.validation_ratio) || !std::isfinite(options.test_ratio) ||
        options.validation_ratio < 0 || options.test_ratio < 0 ||
        options.validation_ratio + options.test_ratio >= 1)
        throw std::invalid_argument("Split ratios must be non-negative with sum below one");
    std::vector<std::pair<std::filesystem::path, DatasetSplit>> files;
    if (std::filesystem::is_directory(options.corpus)) {
        if (!options.validation_corpus.empty() || !options.test_corpus.empty())
            throw std::invalid_argument("Directory input already describes official splits");
        auto directory = options.corpus;
        if (std::filesystem::is_directory(directory / "data")) directory /= "data";
        for (const auto& file : std::filesystem::directory_iterator(directory)) {
            const auto extension = file.path().extension().string();
            if (!file.is_regular_file() || (extension != ".json" && extension != ".jsonl" && extension != ".ndjson")) continue;
            const auto name = file.path().filename().string();
            DatasetSplit split;
            if (name.starts_with("train")) split = DatasetSplit::training;
            else if (name.starts_with("validation") || name.starts_with("valid") || name.starts_with("dev")) split = DatasetSplit::validation;
            else if (name.starts_with("test")) split = DatasetSplit::test;
            else continue;
            files.emplace_back(file.path(), split);
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) throw std::invalid_argument("No train/validation/test JSON shards found");
    } else {
        const bool explicit_splits = !options.validation_corpus.empty() || !options.test_corpus.empty();
        files.emplace_back(options.corpus, explicit_splits ? DatasetSplit::training : DatasetSplit::unspecified);
        if (!options.validation_corpus.empty()) files.emplace_back(options.validation_corpus, DatasetSplit::validation);
        if (!options.test_corpus.empty()) files.emplace_back(options.test_corpus, DatasetSplit::test);
    }
    ConversationDataset result;
    std::string manifest;
    std::vector<Conversation> records;
    std::map<std::string, DatasetSplit> seen_content;
    std::map<std::string, std::pair<std::string, DatasetSplit>> seen_ids;
    std::map<std::string,std::string> message_owners;
    for (const auto& [path, forced] : files) {
        manifest += std::filesystem::absolute(path).lexically_normal().string() + ":" +
            std::to_string(static_cast<int>(forced)) + ":" + file_fingerprint(path) + "\n";
        const auto stats = read_conversations(path, options.reader, [&](Conversation&& record) {
            for(const auto& id:record.message_ids) {
                const auto [owner,inserted]=message_owners.emplace(id,record.group_id);
                if(!inserted && owner->second!=record.group_id)
                    throw std::invalid_argument("OASST2 message_id reused across trees: "+id);
            }
            if (forced != DatasetSplit::unspecified) {
                if (record.split != DatasetSplit::unspecified && record.split != forced)
                    throw std::invalid_argument("Row split conflicts with file split: " + record.id);
                record.split = forced;
            }
            const auto key = conversation_fingerprint(record);
            if (!record.id.empty()) {
                auto [it, inserted] = seen_ids.emplace(record.id, std::pair{key, record.split});
                if (!inserted && it->second != std::pair{key, record.split})
                    throw std::invalid_argument("Conversation id reused with different content/split: " + record.id);
            }
            auto [it, inserted] = seen_content.emplace(key, record.split);
            if (!inserted) {
                if (it->second != record.split) throw std::invalid_argument("Conversation leaks across official splits: " + record.id);
                ++result.stats.duplicates;
                return;
            }
            records.push_back(std::move(record));
        });
        result.stats.accepted += stats.accepted;
        result.stats.rejected += stats.rejected;
        result.stats.trees+=stats.trees;result.stats.usable_trees+=stats.usable_trees;result.stats.nodes+=stats.nodes;
        result.stats.language_pruned+=stats.language_pruned;result.stats.quality_pruned+=stats.quality_pruned;
        for(const auto& [lang,count]:stats.languages)result.stats.languages[lang]+=count;
        for (const auto& diagnostic : stats.diagnostics)
            if (result.stats.diagnostics.size() < 20) result.stats.diagnostics.push_back(diagnostic);
    }
    bool official = false, unspecified = false;
    for (const auto& record : records) {
        official |= record.split != DatasetSplit::unspecified;
        unspecified |= record.split == DatasetSplit::unspecified;
    }
    if (official && unspecified) throw std::invalid_argument("Cannot mix labelled and unlabelled conversation splits");
    if (!official) {
        if(options.reader.dataset_schema=="oasst2") {
            std::map<std::string,DatasetSplit> groups;
            for(const auto& record:records)groups.emplace(record.group_id,DatasetSplit::training);
            std::vector<std::pair<std::string,std::string>> order;
            for(const auto& [id,split]:groups)order.emplace_back(content_fingerprint(std::to_string(options.split_seed)+":"+id),id);
            std::sort(order.begin(),order.end());
            const auto count=[&](double ratio){return ratio==0 || order.size()<2?std::size_t{0}:std::max<std::size_t>(1,static_cast<std::size_t>(order.size()*ratio));};
            const auto validation=count(options.validation_ratio),test=count(options.test_ratio);
            if(validation+test>=order.size() && !order.empty())throw std::invalid_argument("Too few trees for requested splits");
            for(std::size_t i=0;i<order.size();++i)groups[order[i].second]=i<validation?DatasetSplit::validation:i<validation+test?DatasetSplit::test:DatasetSplit::training;
            for(auto& record:records)record.split=groups.at(record.group_id);
        } else {
        std::vector<std::pair<std::string, std::size_t>> order;
        for (std::size_t i = 0; i < records.size(); ++i)
            order.emplace_back(content_fingerprint(std::to_string(options.split_seed) + ":" + conversation_fingerprint(records[i])), i);
        std::sort(order.begin(), order.end());
        const auto heldout_count = [&](double ratio) {
            return ratio == 0 || records.size() < 2 ? std::size_t{0} :
                std::max<std::size_t>(1, static_cast<std::size_t>(records.size() * ratio));
        };
        const auto validation = heldout_count(options.validation_ratio);
        const auto test = heldout_count(options.test_ratio);
        if (validation + test >= records.size() && !records.empty())
            throw std::invalid_argument("Too few conversations for requested splits");
        for (std::size_t i = 0; i < order.size(); ++i)
            records[order[i].second].split = i < validation ? DatasetSplit::validation :
                i < validation + test ? DatasetSplit::test : DatasetSplit::training;
        }
    }
    std::map<std::string,DatasetSplit> group_splits;
    for(const auto& record:records)if(!record.group_id.empty()) {
        const auto [group,inserted]=group_splits.emplace(record.group_id,record.split);
        if(!inserted && group->second!=record.split)throw std::invalid_argument("Conversation tree leaks across splits");
    }
    for (auto& record : records) {
        auto& destination = record.split == DatasetSplit::training ? result.training :
            record.split == DatasetSplit::validation ? result.validation : result.test;
        destination.push_back(std::move(record));
    }
    if (result.training.empty()) throw std::invalid_argument("Dataset has no training conversations");
    result.fingerprint = content_fingerprint(manifest);
    return result;
}
} // namespace mini_gpt
