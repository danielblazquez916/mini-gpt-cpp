#include "mini_gpt/conversation.hpp"
#include "mini_gpt/data_loader.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
namespace fs = std::filesystem;
using mini_gpt::Conversation;
using mini_gpt::MessageRole;
using mini_gpt::BPETokenizer;
constexpr std::array splits{"train", "validation", "test"};
constexpr std::array categories{"cotidiana", "sarcasmo", "util", "absurdo", "tecnologia", "pique", "emociones"};
constexpr std::array quota{250, 250, 150, 100, 100, 100, 50};
const std::set<std::string> swears{
    "acojonante", "boludo", "boluda", "cabrón", "cabrona", "cabrones", "cagada", "capullo", "capulla", "chingada",
    "cojones", "cojonuda", "cojonudo", "coño", "coñazo", "culero", "culo", "desgraciado",
    "desgraciada", "gilipollas", "hostia", "hostias", "imbécil",
    "inútil", "joder", "jodido", "jodida", "jodas", "mierda", "mierdas", "pendejo", "pendeja", "pendejada",
    "mames", "pinche", "putada", "puta", "putas", "puto", "putos", "subnormal", "tarado", "carajo"};

void require(bool ok, std::string message) {
    if (!ok) throw std::runtime_error(std::move(message));
}
std::vector<std::string> fields(std::string_view row, char separator) {
    std::vector<std::string> out;
    while (true) {
        const auto end = row.find(separator);
        auto cell = row.substr(0, end);
        const auto first = cell.find_first_not_of(" \r\t");
        const auto last = cell.find_last_not_of(" \r\t");
        out.emplace_back(first == cell.npos ? "" : cell.substr(first, last - first + 1));
        if (end == row.npos) return out;
        row.remove_prefix(end + 1);
    }
}
std::string quote(std::string_view value) {
    std::string out = "\"";
    constexpr char hex[] = "0123456789abcdef";
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') {
            out += '\\';
            out += static_cast<char>(ch);
        } else if (ch < 0x20) {
            out += "\\u00";
            out += hex[ch >> 4];
            out += hex[ch & 15];
        } else out += static_cast<char>(ch);
    }
    return out + '"';
}
std::vector<std::string> words(std::string_view text, bool fold_accents = false) {
    std::vector<std::string> result;
    std::string current;
    const auto flush = [&] {
        if (!current.empty()) result.push_back(std::move(current));
        current.clear();
    };
    for (std::size_t i = 0; i < text.size();) {
        const auto c = static_cast<unsigned char>(text[i]);
        if (c < 128) {
            if (std::isalnum(c)) current += static_cast<char>(std::tolower(c));
            else flush();
            ++i;
            continue;
        }
        const std::size_t width = c < 0xe0 ? 2 : c < 0xf0 ? 3 : 4;
        const auto point = text.substr(i, width);
        constexpr std::string_view lower[] = {"á","é","í","ó","ú","ü","ñ"};
        constexpr std::string_view upper[] = {"Á","É","Í","Ó","Ú","Ü","Ñ"};
        bool letter = false;
        for (std::size_t j = 0; j < 7; ++j) if (point == lower[j] || point == upper[j]) {
            if (fold_accents) current += "aeiouun"[j];
            else current += lower[j];
            letter = true;
            break;
        }
        if (!letter) flush();
        i += width;
    }
    flush();
    return result;
}
std::string join(std::span<const std::string> items) {
    std::string out;
    for (const auto& item : items) {
        if (!out.empty()) out += ' ';
        out += item;
    }
    return out;
}
std::vector<std::string> shingles(const std::vector<std::string>& items) {
    std::vector<std::string> grams;
    for (std::size_t i = 0; i + 2 < items.size(); ++i)
        grams.push_back(join(std::span(items).subspan(i, 3)));
    std::sort(grams.begin(), grams.end());
    grams.erase(std::unique(grams.begin(), grams.end()), grams.end());
    return grams;
}
class SimilarityIndex {
    std::unordered_map<std::string, std::vector<std::size_t>> index_;
    std::vector<std::size_t> sizes_;
public:
    std::vector<std::pair<std::size_t, double>> add(const std::vector<std::string>& grams, double min_similarity) {
        std::unordered_map<std::size_t, std::size_t> counts;
        for (const auto& gram : grams) {
            auto& postings = index_[gram];
            for (auto other : postings) ++counts[other];
            postings.push_back(sizes_.size());
        }
        std::vector<std::pair<std::size_t, double>> hits;
        for (const auto& [other, intersection] : counts) {
            const double score = double(intersection) / (sizes_[other] + grams.size() - intersection);
            if (score >= min_similarity) hits.emplace_back(other, score);
        }
        sizes_.push_back(grams.size());
        std::sort(hits.begin(), hits.end());
        return hits;
    }
};
struct Record {
    Conversation chat;
    std::string category, split, family, intent, source;
};
bool identifier(std::string_view value) {
    return !value.empty() && std::ranges::all_of(value, [](char ch) {
        return (ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9') || ch == '_';
    });
}
const std::string& intent_of(const Record& record) {
    return record.intent.empty() ? record.family : record.intent;
}
Conversation parse_messages(std::span<const std::string> cells, const std::string& location) {
    require(cells.size() >= 2 && cells.size() % 2 == 0, "Invalid message count in " + location);
    Conversation chat;
    for (std::size_t i = 0; i < cells.size(); ++i) {
        require(!cells[i].empty() && cells[i].find("<|") == std::string::npos, "Invalid message in " + location);
        chat.messages.push_back({i % 2 ? MessageRole::assistant : MessageRole::user, cells[i]});
    }
    mini_gpt::validate_conversation(chat);
    return chat;
}
std::vector<Record> ingest(const fs::path& source) {
    std::vector<fs::path> paths;
    for (const auto& f : fs::directory_iterator(source))
        if (f.is_regular_file() && f.path().extension() == ".chat") paths.push_back(f.path());
    std::sort(paths.begin(), paths.end());
    require(!paths.empty(), "No .chat shards");
    std::vector<Record> data;
    for (const auto& path : paths) {
        const auto begin = data.size();
        std::ifstream file(path, std::ios::binary);
        std::string line;
        require(bool(std::getline(file, line)), "Empty shard " + path.string());
        const auto header = fields(line, '|');
        const bool has_intent = header.size() == 3 && header[2] == "intents-v1";
        require((header.size() == 2 || has_intent) && std::ranges::find(categories, header[0]) != categories.end() &&
            std::ranges::find(splits, header[1]) != splits.end(), "Invalid shard header " + path.string());
        const std::size_t message_start = has_intent ? 2 : 1;
        for (std::size_t row = 2; std::getline(file, line); ++row) {
            if (line.empty() || line == "\r") continue;
            auto cells = fields(line, '|');
            const auto location = path.parent_path().filename().string() + "/" + path.filename().string() + ":" +
                std::to_string(row);
            require(cells.size() >= message_start + 2 && !cells.front().empty(), "Invalid authoring row " + location);
            Record rec;
            rec.source = location;
            rec.category = header[0];
            rec.split = header[1];
            rec.family = std::move(cells.front());
            if (has_intent) {
                rec.intent = std::move(cells[1]);
                require(identifier(rec.family) && identifier(rec.intent), "Invalid family or intent in " + location);
            }
            rec.chat = parse_messages(std::span(cells).subspan(message_start), location);
            rec.chat.id = "cc-" + mini_gpt::conversation_fingerprint(rec.chat);
            data.push_back(std::move(rec));
        }
        require(!file.bad(), "Shard IO error " + path.string());
        require(data.size() > begin, "Shard has no conversations " + path.string());
        std::cout << "SHARD " << path.filename().string() << " count=" << data.size() - begin
            << " fingerprint=" << mini_gpt::file_fingerprint(path) << '\n';
    }
    return data;
}
std::string jsonl(const Record& record) {
    std::string line = "{\"id\":" + quote(record.chat.id) + ",\"metadata\":{\"split\":" + quote(record.split) +
        ",\"category\":" + quote(record.category) + ",\"semantic_group\":" + quote(record.family);
    if (!record.intent.empty()) line += ",\"intent\":" + quote(record.intent);
    line += "},\"messages\":[";
    for (std::size_t i = 0; i < record.chat.messages.size(); ++i) {
        const auto& message = record.chat.messages[i];
        if (i) line += ',';
        line += "{\"role\":" + quote(message.role == MessageRole::user ? "user" : "assistant") +
            ",\"content\":" + quote(message.content) + "}";
    }
    return line + "]}\n";
}
struct Audit {
    std::map<std::string, std::string> groups;
    std::map<std::string, std::size_t> split_count, category_count, intent_count, turns, responses, openings;
    std::map<std::string, std::size_t> user_profanity, assistant_profanity;
    std::map<std::pair<std::string, std::string>, std::size_t> distribution;
    std::map<std::string, std::size_t> assistant_swears_by_category;
    std::array<std::size_t, 2> swearing_messages{};
    std::vector<std::size_t> lengths, response_lengths;
    std::set<std::string> user_words, assistant_words;
    std::set<std::uint32_t> bpe_types;
    std::size_t user_tokens = 0, assistant_tokens = 0, supervised_tokens = 0;
    std::size_t exact = 0, near = 0, near_cross = 0, group_leaks = 0, prompt_leaks = 0, too_long = 0;
    std::size_t total_words_u = 0, total_words_a = 0, bytes = 0;

    Audit(const std::vector<Record>& data, const BPETokenizer& tokenizer, bool expansion = false) {
        std::unordered_map<std::string, std::size_t> exacts, first_prompts;
        std::map<std::string, std::string> group_intents;
        SimilarityIndex all_chats, prompts;
        for (std::size_t i = 0; i < data.size(); ++i) {
            const auto& record = data[i];
            const auto [where, inserted] = groups.emplace(record.family, record.split);
            if (!inserted && where->second != record.split) { ++group_leaks; std::cout << "LEAK " << record.family << '\n'; }
            if (expansion) {
                const auto& intent = intent_of(record);
                const auto [existing, fresh] = group_intents.emplace(record.family, intent);
                require(fresh || existing->second == intent, "Conflicting intent for group " + record.family);
                ++intent_count[intent];
            }
            ++distribution[{record.split, record.category}];
            ++split_count[record.split];
            ++category_count[record.category];
            ++turns[std::to_string(std::min<std::size_t>(3, record.chat.messages.size() / 2))];
            bytes += jsonl(record).size();
            const auto encoded = mini_gpt::encode_conversation(tokenizer, record.chat, true);
            bpe_types.insert(encoded.ids.begin(), encoded.ids.end());
            lengths.push_back(encoded.ids.size());
            if (encoded.ids.size() > 256) {
                ++too_long;
                std::cout << "OVER_256 " << record.source << ' ' << encoded.ids.size() << '\n';
            }
            supervised_tokens += std::accumulate(encoded.supervision.begin(), encoded.supervision.end(), std::size_t{0});
            std::string normalized_chat;
            std::vector<std::string> dialogue_words;
            for (const auto& msg : record.chat.messages) {
                const auto vocabulary = words(msg.content);
                const auto folded = words(msg.content, true);
                normalized_chat += std::to_string(folded.size()) + ':' + join(folded) + '\n';
                dialogue_words.insert(dialogue_words.end(), folded.begin(), folded.end());
                const auto bpe_length = tokenizer.encode_text(" " + msg.content + " ").size();
                const bool assistant = msg.role == MessageRole::assistant;
                auto& profanity = assistant ? assistant_profanity : user_profanity;
                bool swearing = false;
                for (const auto& term : vocabulary) {
                    if (!swears.contains(term)) continue;
                    ++profanity[term];
                    swearing = true;
                }
                swearing_messages[assistant] += swearing;
                if (!assistant) {
                    user_words.insert(vocabulary.begin(), vocabulary.end());
                    user_tokens += bpe_length;
                    total_words_u += vocabulary.size();
                    continue;
                }
                assistant_tokens += bpe_length;
                total_words_a += vocabulary.size();
                response_lengths.push_back(vocabulary.size());
                assistant_words.insert(vocabulary.begin(), vocabulary.end());
                ++responses[join(folded)];
                if (folded.size() >= 3) ++openings[join(std::span(folded).first(3))];
                assistant_swears_by_category[record.category] += swearing;
            }
            auto [exact_it, unique] = exacts.emplace(normalized_chat, i);
            if (!unique) {
                ++exact;
                std::cout << "DUP " << data[exact_it->second].source << ' ' << record.source << '\n';
            }
            const auto log_hits = [&](const auto& hits, std::string_view type) {
                for (auto [other, score] : hits) {
                    ++near;
                    near_cross += data[other].split != record.split;
                    std::cout << "NEAR " << type << ' ' << data[other].source << ' ' << record.source << ' ' << score << '\n';
                }
            };
            log_hits(all_chats.add(shingles(dialogue_words), .78), "chat");
            const auto prompt_words = words(record.chat.messages.front().content, true);
            if (expansion) {
                const auto [prompt, fresh] = first_prompts.emplace(join(prompt_words), i);
                if (!fresh && data[prompt->second].split != record.split) {
                    ++prompt_leaks;
                    std::cout << "LEAK first-prompt " << data[prompt->second].source << ' ' << record.source << '\n';
                }
            }
            const bool enough = prompt_words.size() >= 7;
            for (const auto& [other, score] : prompts.add(enough ? shingles(prompt_words) : std::vector<std::string>{}, .86)) {
                if (data[other].split == record.split) continue;
                ++near_cross;
                std::cout << "NEAR prompt-cross " << data[other].source << ' ' << record.source << ' ' << score << '\n';
            }
        }
    }
    void print() {
        const auto series = [](std::vector<std::size_t>& values, std::string_view label) {
            if (values.empty()) return;
            std::sort(values.begin(), values.end());
            const auto at = [&](std::size_t p) { return values[(values.size() * p + 99) / 100 - 1]; };
            const auto total = std::accumulate(values.begin(), values.end(), std::size_t{0});
            std::cout << label << " count=" << values.size() << " total=" << total
                << " mean=" << double(total) / values.size() << " median=" << at(50) << " p90=" << at(90)
                << " p95=" << at(95) << " p99=" << at(99) << " max=" << values.back() << '\n';
        };
        series(lengths, "TOKENS");
        series(response_lengths, "ASSISTANT_WORDS");
        std::cout << "RESPONSE_LENGTH within_5_50=" << std::ranges::count_if(response_lengths,
            [](auto words) { return words >= 5 && words <= 50; })
            << " within_5_35=" << std::ranges::count_if(response_lengths,
            [](auto words) { return words >= 5 && words <= 35; }) << '\n';
        for (const auto& [key, n] : distribution)
            std::cout << "DISTRIBUTION " << key.first << ' ' << key.second << ' ' << n << '\n';
        for (const auto& [key, n] : turns) std::cout << "EXCHANGES " << key << ' ' << n << '\n';
        for (const auto& [key, n] : intent_count) std::cout << "INTENT " << key << ' ' << n << '\n';
        for (const auto& [key, n] : assistant_profanity) std::cout << "SWEAR assistant " << key << ' ' << n << '\n';
        for (const auto& [key, n] : user_profanity) std::cout << "SWEAR user " << key << ' ' << n << '\n';
        for (const auto& [key, n] : assistant_swears_by_category)
            std::cout << "SWEAR_RESPONSES_BY_CATEGORY " << key << ' ' << n << '\n';
        for (const auto& [key, n] : responses) if (n > 1) std::cout << "REPEATED_RESPONSE " << n << ' ' << key << '\n';
        for (const auto& [key, n] : openings) if (n > 2) std::cout << "REPEATED_OPENING " << n << ' ' << key << '\n';
        std::cout << "SUMMARY bytes=" << bytes << " user_bpe=" << user_tokens << " assistant_bpe=" << assistant_tokens
            << " assistant_only_targets=" << supervised_tokens << " bpe_types=" << bpe_types.size()
            << " user_word_types=" << user_words.size() << " assistant_word_types=" << assistant_words.size()
            << " user_words=" << total_words_u << " assistant_words=" << total_words_a
            << " swearing_user_messages=" << swearing_messages[0] << " swearing_responses=" << swearing_messages[1]
            << " semantic_groups=" << groups.size()
            << " exact=" << exact << " near_pairs=" << near << " near_cross=" << near_cross << " group_leaks=" << group_leaks
            << " prompt_leaks=" << prompt_leaks << " intents=" << intent_count.size() << " over_256=" << too_long << '\n';
    }
    void gate(std::string_view profile) {
        require(!exact && !near && !near_cross && !group_leaks && !prompt_leaks,
            "Resolve duplicate/similarity/group findings before publication");
        if (profile == "snapshot") {
            require(too_long <= lengths.size() / 20, "Fewer than 95% within the context");
            return;
        }
        const std::size_t multiplier = profile == "full" ? 100 : profile == "v30" ? 30 : 1;
        require(split_count["train"] == 900 * multiplier && split_count["validation"] == 50 * multiplier &&
            split_count["test"] == 50 * multiplier, "Wrong number of conversations in one or more splits");
        for (std::size_t i = 0; i < categories.size(); ++i)
            require(category_count[categories[i]] == quota[i] * multiplier, "Wrong category quota " + std::string(categories[i]));
        require(too_long <= 50 * multiplier, "Fewer than 95% within the context");
        if (profile == "v30") return;
        for (const auto& [key, target] : {std::pair{"1", 650U}, {"2", 250U}, {"3", 100U}}) {
            const auto n = turns[key];
            require(n + 35 * multiplier >= target * multiplier && n <= (target + 35) * multiplier,
                "Conversation turn distribution outside tolerance");
        }
    }
};

std::size_t check_batches(mini_gpt::TextDataLoader& loader, bool training, std::string_view split) {
    std::size_t windows = 0, real = 0, supervised = 0;
    while (const auto batch = training ? loader.next_batch() : loader.next_validation_batch()) {
        windows += batch->batch_size;
        for (std::size_t row = 0; row < batch->batch_size; ++row) {
            const auto offset = row * batch->seq_len;
            const auto length = batch->row_lengths.at(row);
            for (std::size_t i = 0; i + 1 < length; ++i) {
                require(batch->targets[offset + i] == batch->inputs[offset + i + 1], "Wrong target shift");
            }
            for (std::size_t i = length; i < batch->seq_len; ++i)
                require(batch->mask[offset + i] == 0, "Supervised padding");
        }
        real += batch->real_tokens;
        supervised += batch->supervised_tokens;
    }
    std::cout << "BATCHES " << split << " windows=" << windows << " real=" << real
        << " supervised=" << supervised << " padding=" << windows * loader.seq_len() - real << '\n';
    return supervised;
}

void publish(const fs::path& output, const std::vector<Record>& data, const Audit& audit,
    const BPETokenizer& tokenizer) {
    require(!fs::exists(output), "Output directory already exists");
    auto stage = output;
    stage += ".pending";
    require(fs::create_directories(stage), "Existing staging directory requires inspection");
    for (const char* split : splits) {
        std::ofstream file(stage / (std::string(split) + ".jsonl"), std::ios::binary);
        for (const auto& record : data) if (record.split == split) file << jsonl(record);
        file.close();
        require(bool(file), "JSONL write failure");
    }
    mini_gpt::ConversationDatasetOptions options;
    options.corpus = stage;
    const auto parsed = mini_gpt::load_conversation_dataset(options);
    require(parsed.training.size() == audit.split_count.at("train") &&
        parsed.validation.size() == audit.split_count.at("validation") && parsed.test.size() == audit.split_count.at("test") &&
        parsed.stats.rejected == 0 && parsed.stats.duplicates == 0, "Production DataLoader rejected dataset");
    mini_gpt::TextDataLoader train_validation(
        mini_gpt::encode_conversations(tokenizer, parsed.training, true),
        mini_gpt::encode_conversations(tokenizer, parsed.validation, true), 256, 4, 42, false);
    mini_gpt::TextDataLoader test({}, mini_gpt::encode_conversations(tokenizer, parsed.test, true), 256, 4, 42, false);
    const auto train_targets = check_batches(train_validation, true, "train");
    const auto validation_targets = check_batches(train_validation, false, "validation");
    const auto test_targets = check_batches(test, false, "test");
    require(train_targets + validation_targets + test_targets == audit.supervised_tokens, "Missing assistant-only targets");
    // Windows rename refuses an existing destination. Stage and output share a parent.
    require(!fs::exists(output), "Output appeared during validation");
    fs::rename(stage, output);
    std::cout << "PUBLISHED " << output.string() << " records=" << data.size() << " reader_rejected=0 reader_duplicates=0\n";
}

void write_evaluation(const fs::path& source, const fs::path& output, std::span<const Record> corpus,
    const BPETokenizer& tokenizer) {
    constexpr std::array kinds{"seen", "paraphrase", "related", "novel", "context"};
    std::map<std::string, const Record*> training;
    std::set<std::string> corpus_intents, user_texts, reference_texts;
    for (const auto& record : corpus) {
        if (record.split == "train") training.emplace(record.chat.id, &record);
        corpus_intents.insert(intent_of(record));
        for (const auto& message : record.chat.messages) {
            auto& texts = message.role == MessageRole::user ? user_texts : reference_texts;
            texts.insert(join(words(message.content, true)));
        }
    }
    const auto base_record = [&](const std::string& id) -> const Record& {
        const auto it = training.find(id);
        require(it != training.end(), "Evaluation anchor absent from train: " + id);
        return *it->second;
    };
    const auto input = mini_gpt::read_utf8_file(source);
    std::istringstream lines(input);
    std::string line, rendered;
    std::set<std::string> ids, fresh_queries;
    std::map<std::string, std::size_t> counts;
    for (std::size_t lineno = 1; std::getline(lines, line); ++lineno) {
        if (line.empty() || line == "\r" || line.front() == '#') continue;
        const auto cells = fields(line, '|');
        const auto location = source.filename().string() + ":" + std::to_string(lineno);
        require(cells.size() >= 4 && std::ranges::find(kinds, cells[0]) != kinds.end() &&
            identifier(cells[1]) && ids.insert(cells[1]).second, "Invalid evaluation case " + location);
        const auto& kind = cells[0];
        Conversation example;
        std::string intent, anchor, rubric;
        if (kind == "seen") {
            require(cells.size() == 4, "Invalid seen case " + location);
            anchor = cells[2];
            const auto& record = base_record(anchor);
            example = record.chat;
            intent = intent_of(record);
            rubric = cells[3];
        } else {
            require(cells.size() >= 7 && identifier(cells[2]), "Invalid evaluation fields " + location);
            intent = cells[2];
            anchor = cells[3];
            rubric = cells[4];
            if (kind == "novel") {
                require(anchor == "-" && !corpus_intents.contains(intent), "Novel intent already in corpus " + location);
            } else {
                require(intent_of(base_record(anchor)) == intent, "Evaluation anchor and intent differ " + location);
            }
            example = parse_messages(std::span(cells).subspan(5), location);
            require(example.messages.size() >= (kind == "context" ? 4 : 2), "Missing context turn " + location);
            for (const auto& message : example.messages) {
                const auto normalized = join(words(message.content, true));
                if (message.role == MessageRole::user) {
                    require(!user_texts.contains(normalized), "Held-out user text present in corpus " + location);
                    require(fresh_queries.insert(normalized).second, "Duplicate held-out evaluation prompt " + location);
                } else {
                    require(!reference_texts.contains(normalized), "Held-out reference present in corpus " + location);
                }
            }
        }
        require(!rubric.empty(), "Empty scoring rubric " + location);
        const auto tokens = mini_gpt::encode_conversation(tokenizer, example).ids.size();
        require(tokens <= 256, "Evaluation case exceeds the model context " + location);
        rendered += "{\"id\":" + quote(cells[1]) + ",\"case_type\":" + quote(kind) + ",\"intent\":" + quote(intent) +
            ",\"training_anchor\":" + (anchor == "-" ? std::string("null") : quote(anchor)) +
            ",\"rubric\":" + quote(rubric) + ",\"bpe_tokens_with_reference\":" + std::to_string(tokens) + ",\"prompt\":[";
        for (std::size_t i = 0; i + 1 < example.messages.size(); ++i) {
            if (i) rendered += ',';
            rendered += "{\"role\":" + quote(i % 2 ? "assistant" : "user") +
                ",\"content\":" + quote(example.messages[i].content) + '}';
        }
        rendered += "],\"reference\":" + quote(example.messages.back().content) + "}\n";
        ++counts[kind];
    }
    for (const auto kind : kinds) require(counts.contains(kind), "Missing case type " + std::string(kind));
    require(!fs::exists(output), "Evaluation output already exists");
    auto stage = output;
    stage += ".pending";
    require(!fs::exists(stage), "Existing evaluation staging file requires inspection");
    if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
    std::ofstream file(stage, std::ios::binary);
    file << rendered;
    file.close();
    require(bool(file), "Evaluation write failure");
    require(!fs::exists(output), "Evaluation output appeared during write");
    fs::rename(stage, output);
    for (const auto& [kind, count] : counts) std::cout << "EVAL " << kind << ' ' << count << '\n';
    std::cout << "EVAL_PUBLISHED " << output.string() << " records=" << ids.size() << '\n';
}

std::vector<Record> ingest_expansion(const fs::path& base, const fs::path& additions) {
    auto data = ingest(base);
    auto more = ingest(additions);
    require(std::ranges::all_of(more, [](const Record& record) { return !record.intent.empty(); }),
        "Expansion shards need an intentions header");
    std::cout << "EXPANSION base=" << data.size() << " additions=" << more.size() << '\n';
    data.insert(data.end(), std::make_move_iterator(more.begin()), std::make_move_iterator(more.end()));
    return data;
}

BPETokenizer load_tokenizer(const fs::path& path) {
    auto tokenizer = BPETokenizer::load(path);
    require(tokenizer.vocab_size() == 8192, "Expected current 8192-token tokenizer");
    std::cout << "TOKENIZER " << path.string() << " fingerprint=" << mini_gpt::file_fingerprint(path) << '\n';
    return tokenizer;
}

void self_test() {
    require(join(words("¡COÑO, pájaro! 10", true)) == "cono pajaro 10", "UTF-8 folding");
    require(quote("a\"\n\\") == "\"a\\\"\\u000a\\\\\"", "JSON escaping");
    SimilarityIndex index;
    const auto grams = shingles(words("quiero un plato grande sin migas dentro"));
    require(index.add(grams, .78).empty() && index.add(grams, .78).at(0).second == 1, "Similarity detection");
    require(index.add(shingles(words("dame otro vaso con un marcador roto")), .78).empty(), "Similarity false match");
    require(fields(" familia | ¿qué? | bien \r", '|').size() == 3, "Shard parser");
    require(identifier("a_calor_1") && !identifier("mal - grupo"), "Semantic label validation");
    const auto example = parse_messages(fields("¿Qué tal? | Aquí sigo. | ¿Currando? | A ratos.", '|'), "fixture");
    require(example.messages.size() == 4 && example.messages.back().role == MessageRole::assistant, "Turn parsing");
    std::cout << "Self-test OK\n";
}
}

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--self-test") { self_test(); return 0; }
    if (argc >= 2 && std::string_view(argv[1]) == "--extend") {
        require(argc == 5 || argc == 7, "Usage: custom_chat_pipeline --extend PILOT EXTRA TOKENIZER [snapshot|v30 OUT_DIR]");
        const auto tokenizer = load_tokenizer(argv[4]);
        const auto data = ingest_expansion(argv[2], argv[3]);
        Audit audit(data, tokenizer, true);
        audit.print();
        if (argc == 7) {
            const std::string_view profile = argv[5];
            require(profile == "snapshot" || profile == "v30", "Unknown expansion profile");
            audit.gate(profile);
            publish(argv[6], data, audit, tokenizer);
        }
        return 0;
    }
    if (argc >= 2 && std::string_view(argv[1]) == "--evaluate") {
        require(argc == 7, "Usage: custom_chat_pipeline --evaluate PILOT EXTRA TOKENIZER CASES OUT_JSONL");
        const auto tokenizer = load_tokenizer(argv[4]);
        const auto data = ingest_expansion(argv[2], argv[3]);
        write_evaluation(argv[5], argv[6], data, tokenizer);
        return 0;
    }
    require(argc == 3 || argc == 5, "Usage: custom_chat_pipeline SHARDS TOKENIZER [pilot|full OUT_DIR]");
    const auto tokenizer = load_tokenizer(argv[2]);
    const auto data = ingest(argv[1]);
    Audit audit(data, tokenizer);
    audit.print();
    if (argc == 5) {
        const std::string_view profile = argv[3];
        require(profile == "pilot" || profile == "full", "Unknown publication profile");
        audit.gate(profile);
        publish(argv[4], data, audit, tokenizer);
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
