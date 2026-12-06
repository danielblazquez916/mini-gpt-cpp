#include "mini_gpt/parquet_dataset.hpp"
#include "mini_gpt/data_loader.hpp"
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <fstream>
#include <future>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <ostream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#ifdef MINI_GPT_ENABLE_PARQUET
#include <duckdb.h>
#endif

namespace mini_gpt {
namespace {
// Only the footer is hashed: never scan a multi-GB shard to fingerprint a 10 MB subset.
std::string footer_identity(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::invalid_argument("Cannot open Parquet: " + path.string());
    const auto size = std::filesystem::file_size(path);
    if (size < 12) throw std::invalid_argument("Truncated Parquet");
    char tail[8]; in.seekg(-8, std::ios::end); in.read(tail, 8);
    std::uint32_t length = 0;
    for (int i = 0; i < 4; ++i) length |= std::uint32_t(static_cast<unsigned char>(tail[i])) << (8 * i);
    if (!in || std::string_view(tail + 4, 4) != "PAR1" || length > size - 12 || length > 64 * 1024 * 1024)
        throw std::invalid_argument("Invalid/unsupported Parquet footer (limit 64 MiB)");
    std::string footer(length, '\0');
    in.seekg(-8 - static_cast<std::streamoff>(length), std::ios::end); in.read(footer.data(), length);
    if (!in) throw std::invalid_argument("Cannot read Parquet footer");
    return std::to_string(size) + ":" + content_fingerprint(footer);
}
#ifdef MINI_GPT_ENABLE_PARQUET
std::string sql_quoted(std::string_view value, char quote) {
    std::string result(1, quote);
    for (char c : value) { result += c; if (c == quote) result += c; }
    return result + quote;
}
struct Result {
    duckdb_result value{};
    ~Result() { duckdb_destroy_result(&value); }
    Result() = default;
    Result(const Result&) = delete;
};
struct Statement {
    duckdb_prepared_statement value{};
    ~Statement() { duckdb_destroy_prepare(&value); }
};
struct Chunk {
    duckdb_data_chunk value{};
    ~Chunk() { duckdb_destroy_data_chunk(&value); }
};
struct Database {
    duckdb_database db{};
    duckdb_connection connection{};
    Database() {
        if (duckdb_open(nullptr, &db) != DuckDBSuccess) throw std::runtime_error("Cannot initialize DuckDB");
        if (duckdb_connect(db, &connection) != DuckDBSuccess) { duckdb_close(&db); throw std::runtime_error("Cannot connect DuckDB"); }
        try {
            query("SET threads=1");
            query("SET memory_limit='128MB'");
            query("SET streaming_buffer_size='1MB'");
            query("SET enable_external_file_cache=false");
            query("SET autoinstall_known_extensions=false");
            query("SET autoload_known_extensions=false");
        } catch (...) { duckdb_disconnect(&connection); duckdb_close(&db); throw; }
    }
    ~Database() { duckdb_disconnect(&connection); duckdb_close(&db); }
    void query(const std::string& sql) {
        Result result;
        if (duckdb_query(connection, sql.c_str(), &result.value) != DuckDBSuccess)
            throw std::runtime_error(duckdb_result_error(&result.value));
    }
};
std::string cell(Result& result, idx_t column, idx_t row) {
    char* value = duckdb_value_varchar(&result.value, column, row);
    std::string text = value ? value : ""; duckdb_free(value); return text;
}
std::string source(const std::filesystem::path& path) {
    // File path is a literal, column names are identifiers. No user-supplied SQL.
    return "read_parquet(" + sql_quoted(std::filesystem::absolute(path).generic_string(), '\'') + ", hive_partitioning=false)";
}
ParquetInfo inspect(Database& db, const std::filesystem::path& path) {
    ParquetInfo info;
    Result schema, metadata;
    const auto sql = "DESCRIBE SELECT * FROM " + source(path);
    if (duckdb_query(db.connection, sql.c_str(), &schema.value) != DuckDBSuccess)
        throw std::invalid_argument(duckdb_result_error(&schema.value));
    for (idx_t row = 0; row < duckdb_row_count(&schema.value); ++row)
        info.columns.push_back({cell(schema, 0, row), cell(schema, 1, row)});
    const auto meta_sql = "SELECT num_rows, num_row_groups FROM parquet_file_metadata(" +
        sql_quoted(std::filesystem::absolute(path).generic_string(), '\'') + ")";
    if (duckdb_query(db.connection, meta_sql.c_str(), &metadata.value) != DuckDBSuccess)
        throw std::invalid_argument(duckdb_result_error(&metadata.value));
    info.rows = duckdb_value_uint64(&metadata.value, 0, 0);
    info.row_groups = duckdb_value_uint64(&metadata.value, 1, 0);
    return info;
}
void start_stream(Database& db, const std::string& sql, Statement& statement, Result& stream) {
    if (duckdb_prepare(db.connection, sql.c_str(), &statement.value) != DuckDBSuccess)
        throw std::invalid_argument(duckdb_prepare_error(statement.value));
    // Pinned 1.4 ABI: request streaming instead of materializing the projection.
    if (duckdb_execute_prepared_streaming(statement.value, &stream.value) != DuckDBSuccess)
        throw std::runtime_error(duckdb_result_error(&stream.value));
    if (!duckdb_result_is_streaming(stream.value)) throw std::runtime_error("Parquet query did not produce a stream");
}
bool row_valid(duckdb_vector vector, idx_t row) {
    auto validity = duckdb_vector_get_validity(vector);
    return !validity || duckdb_validity_row_is_valid(validity, row);
}
std::string_view vector_text(duckdb_vector vector, idx_t row, bool& valid) {
    valid = row_valid(vector, row);
    if (!valid) return {};
    auto* data = static_cast<duckdb_string_t*>(duckdb_vector_get_data(vector));
    return {duckdb_string_t_data(&data[row]), duckdb_string_t_length(data[row])};
}
std::string_view text_at(duckdb_data_chunk chunk, idx_t column, idx_t row, bool& valid) {
    return vector_text(duckdb_data_chunk_get_vector(chunk, column), row, valid);
}

constexpr std::string_view daily_separator = "  |  ";

std::string_view trim_spaces(std::string_view text) {
    const auto start = text.find_first_not_of(" \t\r\n");
    if (start == text.npos) return {};
    return text.substr(start, text.find_last_not_of(" \t\r\n") - start + 1);
}

struct Word {
    std::string normalized;
    std::size_t start, end;
};

std::vector<Word> alignment_words(std::string_view text) {
    std::vector<Word> result;
    bool inside = false;
    for (std::size_t i = 0; i < text.size();) {
        const auto ch = static_cast<unsigned char>(text[i]);
        const std::size_t width = ch < 0x80 ? 1 : ch < 0xe0 ? 2 : ch < 0xf0 ? 3 : 4;
        const auto point = text.substr(i, width);
        const bool letter = width == 1 ? std::isalnum(ch) != 0 :
            std::string_view("¿¡«»“”‘’…–— ").find(point) == std::string_view::npos;
        if (letter) {
            if (!inside) result.push_back({"", i, i});
            if (width == 1) result.back().normalized += static_cast<char>(std::tolower(ch));
            else result.back().normalized += point;
            result.back().end = i + width;
        }
        inside = letter;
        i += width;
    }
    return result;
}

// The translation is refreshed at each source turn. Recover only a suffix
// supported by an exact prefix or a unique, close word alignment at a sentence boundary.
std::string_view appended_translation(std::string_view previous, std::string_view current,
    std::string_view original_turn) {
    const auto english_words = alignment_words(original_turn).size();
    const auto min_words = std::max<std::size_t>(1, (english_words + 2) / 3);
    const auto max_words = 4 + 3 * english_words;
    if (current.starts_with(previous) && current.size() > previous.size()) {
        const auto tail = current.substr(previous.size());
        if (tail.front() == ' ' || tail.starts_with("¿") || tail.starts_with("¡") ||
            std::string_view(".?!").find(previous.back()) != std::string_view::npos) {
            const auto words = alignment_words(tail).size();
            if (words >= min_words && words <= max_words) return trim_spaces(tail);
        }
    }
    const auto before = alignment_words(previous);
    const auto after = alignment_words(current);
    if (before.empty() || after.size() <= min_words) return {};
    const auto limit = before.size() < 4 ? std::size_t{0} : before.size() / 3;
    // One Levenshtein row gives the distance to every possible prefix of current.
    std::vector<std::size_t> cost(after.size() + 1);
    std::iota(cost.begin(), cost.end(), 0);
    for (const auto& word : before) {
        auto diagonal = cost.front()++;
        for (std::size_t j = 1; j <= after.size(); ++j) {
            const auto upper = cost[j];
            cost[j] = std::min({upper + 1, cost[j - 1] + 1,
                diagonal + (word.normalized != after[j - 1].normalized)});
            diagonal = upper;
        }
    }
    std::size_t best = limit + 1, boundary = 0;
    for (std::size_t j = 1; j < after.size(); ++j) {
        if (after.size() - j < min_words || after.size() - j > max_words || cost[j] > limit ||
            cost[j] >= cost.back()) continue;
        const auto gap = current.substr(after[j - 1].end, after[j].start - after[j - 1].end);
        const auto punctuation = gap.find_last_of(".?!");
        if (punctuation == gap.npos) continue;
        // A punctuation boundary inside two numeric fragments is not a sentence.
        if (gap == "." && after[j - 1].normalized.find_first_not_of("0123456789") == std::string::npos &&
            after[j].normalized.find_first_not_of("0123456789") == std::string::npos) continue;
        if (cost[j] <= best) {
            boundary = cost[j] < best ? after[j - 1].end + punctuation + 1 : 0;
            best = cost[j];
        }
    }
    return boundary ? trim_spaces(current.substr(boundary)) : std::string_view{};
}

struct DailyDialogChain {
    std::string original_key;
    Conversation conversation;
};

std::vector<DailyDialogChain> read_daily_dialog(Database& db, const std::filesystem::path& path,
    const DatasetReadOptions& options, DatasetSplit split, DailyDialogSplitStats& stats) {
    const auto info = inspect(db, path);
    for (const std::string_view name : {"dialog", "dialog_es"}) {
        if (std::ranges::none_of(info.columns, [&](const auto& column) {
            return column.name == name && column.type == "VARCHAR";
        })) throw std::invalid_argument("DailyDialog requires VARCHAR column " + std::string(name));
    }
    Statement statement;
    Result stream;
    start_stream(db, "SELECT dialog, dialog_es FROM " + source(path), statement, stream);
    std::vector<DailyDialogChain> chains;
    std::string previous_original, previous_spanish;
    Conversation recovered;
    std::size_t source_turns = 0;
    const auto finish = [&] {
        if (!source_turns) return;
        ++stats.chains;
        stats.odd_endings += source_turns % 2;
        if (recovered.messages.size() % 2) recovered.messages.pop_back();
        if (recovered.messages.empty()) ++stats.unusable_chains;
        else {
            stats.truncated_chains += recovered.messages.size() < source_turns - source_turns % 2;
            recovered.split = split;
            recovered.id = "daily-" + content_fingerprint(previous_original);
            validate_conversation(recovered);
        }
        chains.push_back({content_fingerprint(previous_original), std::move(recovered)});
        recovered = {};
    };
    for (;;) {
        Chunk chunk{duckdb_fetch_chunk(stream.value)};
        if (!chunk.value) {
            if (const char* error = duckdb_result_error(&stream.value); error && *error) throw std::runtime_error(error);
            finish();
            return chains;
        }
        for (idx_t row = 0; row < duckdb_data_chunk_get_size(chunk.value); ++row) {
            bool valid;
            const auto original = trim_spaces(text_at(chunk.value, 0, row, valid));
            const auto location = path.filename().string() + ": row " + std::to_string(stats.rows + 1);
            if (!valid || original.empty() || original.size() > options.max_record_bytes)
                throw std::invalid_argument(location + ": invalid English prefix");
            const auto separator = original.rfind(daily_separator);
            std::string_view english_turn = original;
            if (separator == original.npos) {
                finish();
                if (options.max_records && stats.chains >= options.max_records) return chains;
                source_turns = 0;
                previous_spanish.clear();
            } else {
                if (!source_turns || original.substr(0, separator) != previous_original)
                    throw std::invalid_argument(location + ": DailyDialog prefix is not the preceding row plus one turn");
                english_turn = trim_spaces(original.substr(separator + daily_separator.size()));
                if (english_turn.empty()) throw std::invalid_argument(location + ": empty English turn");
            }
            ++stats.rows;
            auto spanish = trim_spaces(text_at(chunk.value, 1, row, valid));
            try {
                if (spanish.size() > options.max_record_bytes) throw std::invalid_argument("translation exceeds --max-record-bytes");
                static_cast<void>(utf8_codepoint_count(spanish));
            } catch (const std::invalid_argument& error) {
                if (!options.skip_invalid) throw std::invalid_argument(location + ": " + error.what());
                spanish = {};
            }
            stats.missing_translations += spanish.empty();
            if (!spanish.empty() && recovered.messages.size() == source_turns) {
                const auto turn = source_turns == 0 ? spanish : appended_translation(previous_spanish, spanish, english_turn);
                if (!turn.empty()) recovered.messages.push_back({
                    source_turns % 2 == 0 ? MessageRole::user : MessageRole::assistant, std::string(turn)});
            }
            ++source_turns;
            previous_original = original;
            previous_spanish = spanish;
        }
    }
}

constexpr std::string_view alia_tasks =
    "task IN ('chat','qa','context-free_qa','multi-turn','brainstorming','generation')";
constexpr std::string_view alia_math = "(task = 'math' OR dataset_name = 'openr1-math-translate')";

std::string alia_normalize(std::string_view text) {
    std::string normalized;
    normalized.reserve(text.size());
    bool space = false;
    for (unsigned char c : text) {
        if (c < 128 && std::isspace(c)) {
            space = !normalized.empty();
        } else {
            if (space) normalized += ' ';
            space = false;
            normalized += static_cast<char>(c < 128 ? std::tolower(c) : c);
        }
    }
    return normalized;
}

bool contains_any(std::string_view text, std::initializer_list<std::string_view> markers) {
    return std::ranges::any_of(markers, [&](auto marker) { return text.find(marker) != text.npos; });
}

bool alia_advanced_math(std::string_view text) {
    if (contains_any(text, {"ecuación diferencial", "ecuaciones diferenciales", "derivada parcial",
            "transformada de laplace", "transformada de fourier", "integración por partes",
            "espacio vectorial", "\\begin{align", "\\begin{bmatrix", "\\begin{pmatrix", "\\nabla", "\\partial"}))
        return true;
    std::size_t formulae = 0;
    for (const std::string_view marker : {"\\frac", "\\dfrac", "\\sqrt", "\\sum", "\\lim", "\\int_"}) {
        for (auto pos = text.find(marker); pos != text.npos; pos = text.find(marker, pos + marker.size()))
            if (++formulae >= 3) return true;
    }
    return false;
}

struct AliaRecord {
    Conversation chat;
    std::string task, source_name;
    std::vector<std::string> keys;
    std::vector<bool> substantive;
    bool technology = false, humor = false, everyday = false;
};

AliaRecord read_alia_row(duckdb_data_chunk chunk, idx_t row, std::size_t max_bytes) {
    bool valid;
    AliaRecord record;
    record.chat.id = text_at(chunk, 0, row, valid);
    if (!valid || record.chat.id.empty()) throw std::invalid_argument("Missing ALIA id");
    record.task = text_at(chunk, 1, row, valid);
    record.source_name = text_at(chunk, 3, row, valid);
    const auto messages = duckdb_data_chunk_get_vector(chunk, 2);
    if (!row_valid(messages, row)) throw std::invalid_argument("NULL ALIA messages");
    const auto entry = static_cast<const duckdb_list_entry*>(duckdb_vector_get_data(messages))[row];
    const auto children = duckdb_list_vector_get_child(messages);
    const auto roles = duckdb_struct_vector_get_child(children, 0);
    const auto contents = duckdb_struct_vector_get_child(children, 1);
    std::size_t bytes = 0;
    for (idx_t i = entry.offset; i < entry.offset + entry.length; ++i) {
        if (!row_valid(children, i)) throw std::invalid_argument("NULL ALIA turn");
        const auto role_text = vector_text(roles, i, valid);
        MessageRole role;
        if (role_text == "user") role = MessageRole::user;
        else if (role_text == "assistant") role = MessageRole::assistant;
        else if (role_text == "system") role = MessageRole::system;
        else throw std::invalid_argument("Unknown ALIA message role");
        const auto content = trim_spaces(vector_text(contents, i, valid));
        if (!valid || content.empty()) throw std::invalid_argument("Empty ALIA turn");
        if (content.size() > max_bytes - bytes) throw std::invalid_argument("ALIA row exceeds --max-record-bytes");
        bytes += content.size();
        record.chat.messages.push_back({role, std::string(content)});
    }
    validate_conversation(record.chat);
    return record;
}

bool characterize_alia(AliaRecord& record) {
    for (const auto& message : record.chat.messages) {
        const auto normalized = alia_normalize(message.content);
        if (alia_advanced_math(normalized)) return false;
        record.keys.push_back(content_fingerprint(normalized));
        record.substantive.push_back(normalized.size() >= 48 && message.role != MessageRole::system);
        if (message.role != MessageRole::user) continue;
        record.technology |= contains_any(normalized, {"programa", "python", "javascript", "software", "tecnolog",
            "código", "computador", "ordenador", "videojuego", "html", "internet", "inteligencia artificial"});
        record.humor |= contains_any(normalized, {"chiste", "humor", "sarcas", "broma", "gracioso", "graciosa", "parodia"});
        record.everyday |= contains_any(normalized, {"cocina", "cena", "comida", "familia", "mascota",
            "comprar", "amigo", "amiga", "dormir", "fiesta", "viaje", "casa", "trabajo"});
    }
    return true;
}

const std::string& alia_prompt_key(const AliaRecord& record) {
    const auto user = std::ranges::find(record.chat.messages, MessageRole::user, &Message::role);
    return record.keys.at(static_cast<std::size_t>(user - record.chat.messages.begin()));
}

void read_alia_shard(Database& db, const std::filesystem::path& path, const DatasetReadOptions& options,
    ConversationDataset& result, std::vector<AliaRecord>& records,
    std::unordered_map<std::string, std::size_t>& prompts, std::unordered_map<std::string, std::string>& ids) {
    auto& stats = result.alia;
    const auto table = source(path);
    const auto selected = std::string(alia_tasks) + " AND NOT coalesce(" + std::string(alia_math) + ", false)";
    Result count;
    const auto counts = "SELECT count(*), count(*) FILTER (WHERE lang='es'), count(*) FILTER (WHERE lang='es' AND " +
        std::string(alia_math) + "), count(*) FILTER (WHERE lang='es' AND " + selected + ") FROM " + table;
    if (duckdb_query(db.connection, counts.c_str(), &count.value) != DuckDBSuccess)
        throw std::invalid_argument(duckdb_result_error(&count.value));
    const auto spanish = duckdb_value_uint64(&count.value, 1, 0);
    const auto math = duckdb_value_uint64(&count.value, 2, 0);
    stats.source_rows += duckdb_value_uint64(&count.value, 0, 0);
    stats.spanish_rows += spanish;
    stats.labelled_math += math;
    stats.other_tasks += spanish - math - duckdb_value_uint64(&count.value, 3, 0);

    // Project the native list of structs with a fixed child order, independent of the Parquet field order.
    auto sql = "SELECT id::VARCHAR, task::VARCHAR, list_transform(messages, m -> struct_pack("
        "role := m.role::VARCHAR, content := m.content::VARCHAR)), dataset_name::VARCHAR FROM " +
        table + " WHERE lang='es' AND " + selected;
    if (options.max_records) sql += " LIMIT " + std::to_string(options.max_records);
    Statement statement;
    Result stream;
    start_stream(db, sql, statement, stream);
    for (;;) {
        Chunk chunk{duckdb_fetch_chunk(stream.value)};
        if (!chunk.value) {
            if (const char* error = duckdb_result_error(&stream.value); error && *error) throw std::runtime_error(error);
            return;
        }
        for (idx_t row = 0; row < duckdb_data_chunk_get_size(chunk.value); ++row) {
            ++stats.matching_rows;
            AliaRecord record;
            try { record = read_alia_row(chunk.value, row, options.max_record_bytes); }
            catch (const std::invalid_argument& error) {
                const auto message = path.filename().string() + " selected row " + std::to_string(stats.matching_rows) + ": " + error.what();
                if (!options.skip_invalid) throw std::invalid_argument(message);
                ++result.stats.rejected;
                if (result.stats.diagnostics.size() < 20) result.stats.diagnostics.push_back(message);
                continue;
            }
            if (!characterize_alia(record)) { ++stats.residual_math; continue; }
            const auto hash = conversation_fingerprint(record.chat);
            const auto [id, fresh_id] = ids.emplace(record.chat.id, hash);
            if (!fresh_id && id->second != hash) throw std::invalid_argument("Conflicting ALIA id: " + record.chat.id);
            const auto [prompt, fresh] = prompts.emplace(alia_prompt_key(record), records.size());
            if (fresh) records.push_back(std::move(record));
            else {
                ++stats.prompt_duplicates;
                auto& earlier = records[prompt->second];
                if (record.chat.messages.size() > earlier.chat.messages.size() ||
                    (record.chat.messages.size() == earlier.chat.messages.size() && record.chat.id < earlier.chat.id))
                    earlier = std::move(record);
            }
        }
    }
}

void partition_alia(std::vector<AliaRecord>& records, const ConversationDatasetOptions& options,
    ConversationDataset& result, std::string& manifest) {
    if (records.empty()) throw std::invalid_argument("No ALIA conversations after filtering");
    std::vector<std::size_t> parents(records.size());
    std::iota(parents.begin(), parents.end(), 0);
    const auto root = [&](std::size_t i) {
        while (parents[i] != i) { parents[i] = parents[parents[i]]; i = parents[i]; }
        return i;
    };
    std::unordered_map<std::string, std::size_t> owners;
    std::unordered_set<std::string> questions, answers;
    auto& stats = result.alia;
    for (std::size_t i = 0; i < records.size(); ++i) {
        const auto& record = records[i];
        std::size_t replies = 0;
        for (std::size_t turn = 0; turn < record.keys.size(); ++turn) {
            const auto& key = record.keys[turn];
            const auto role = record.chat.messages[turn].role;
            if (role == MessageRole::user) { questions.insert(key); ++stats.user_turns; }
            if (role == MessageRole::assistant) { answers.insert(key); ++replies; }
            if (!record.substantive[turn]) continue;
            const auto [owner, fresh] = owners.emplace(key, i);
            if (!fresh) {
                auto a = root(i), b = root(owner->second);
                parents[std::max(a, b)] = std::min(a, b);
            }
        }
        stats.assistant_turns += replies;
        stats.multi_turn += replies > 1;
        ++stats.tasks[record.task];
        ++stats.sources[record.source_name];
        stats.topics["tecnologia"] += record.technology;
        stats.topics["humor"] += record.humor;
        stats.topics["cotidiana"] += record.everyday;
    }
    stats.unique_questions = questions.size();
    stats.unique_answers = answers.size();

    std::map<std::size_t, std::vector<std::size_t>> components;
    for (std::size_t i = 0; i < records.size(); ++i) components[root(i)].push_back(i);
    stats.groups = components.size();
    std::vector<std::pair<std::string, std::size_t>> order;
    for (const auto& [representative, members] : components) {
        const auto min_prompt = std::ranges::min_element(members, {}, [&](auto i) -> const std::string& {
            return alia_prompt_key(records[i]);
        });
        order.emplace_back(content_fingerprint(std::to_string(options.split_seed) + ":" +
            alia_prompt_key(records[*min_prompt])), representative);
    }
    std::sort(order.begin(), order.end());
    const auto quota = [&](double ratio) {
        return ratio == 0 ? std::size_t{0} : std::max<std::size_t>(1, static_cast<std::size_t>(records.size() * ratio));
    };
    auto validation = quota(options.validation_ratio), test = quota(options.test_ratio);
    for (const auto& [key, representative] : order) {
        const auto& members = components.at(representative);
        auto* destination = &result.training;
        auto split = DatasetSplit::training;
        if (members.size() <= validation) {
            validation -= members.size();
            destination = &result.validation;
            split = DatasetSplit::validation;
        } else if (members.size() <= test) {
            test -= members.size();
            destination = &result.test;
            split = DatasetSplit::test;
        }
        for (auto i : members) {
            auto& chat = records[i].chat;
            chat.split = split;
            chat.group_id = "alia-group-" + key;
            manifest += std::to_string(static_cast<int>(split)) + ':' + key + ':' + chat.id + ':' +
                conversation_fingerprint(chat) + '\n';
            destination->push_back(std::move(chat));
        }
    }
    if (validation || test || result.training.empty())
        throw std::invalid_argument("Cannot fill the requested ALIA splits by intact overlap groups");
    result.stats.accepted = records.size();
    result.stats.duplicates = stats.prompt_duplicates;
}
#endif
}
bool parquet_available() noexcept {
#ifdef MINI_GPT_ENABLE_PARQUET
    return true;
#else
    return false;
#endif
}
ParquetInfo inspect_parquet(const std::filesystem::path& path) {
#ifdef MINI_GPT_ENABLE_PARQUET
    footer_identity(path);
    Database db; return inspect(db, path);
#else
    static_cast<void>(path);
    throw std::invalid_argument("Parquet disabled: configure MINI_GPT_ENABLE_PARQUET=ON with DuckDB");
#endif
}
ConversationDataset load_daily_dialog_parquet(const ConversationDatasetOptions& options) {
#ifndef MINI_GPT_ENABLE_PARQUET
    static_cast<void>(options);
    throw std::invalid_argument("Parquet disabled: configure MINI_GPT_ENABLE_PARQUET=ON with DuckDB");
#else
    const std::array paths{options.corpus, options.validation_corpus, options.test_corpus};
    constexpr std::array splits{DatasetSplit::training, DatasetSplit::validation, DatasetSplit::test};
    if (std::ranges::any_of(paths, [](const auto& path) { return path.empty(); }))
        throw std::invalid_argument("DailyDialog requires explicit train, validation and test Parquet files");
    if (std::filesystem::equivalent(paths[0], paths[1]) || std::filesystem::equivalent(paths[0], paths[2]) ||
        std::filesystem::equivalent(paths[1], paths[2]))
        throw std::invalid_argument("DailyDialog splits must refer to distinct files");

    Database db;
    ConversationDataset result;
    const std::array destinations{&result.training, &result.validation, &result.test};
    std::map<std::string, std::size_t> source_owners, spanish_owners;
    std::set<std::string> used_sources;
    std::string manifest = "daily-dialog-es-adjacent-prefix-v1\n";
    // Retain each duplicate in its highest-priority original split. Record
    // English identity even if that held-out translation cannot be recovered.
    for (std::size_t i = paths.size(); i-- > 0;) {
        const auto& path = paths[i];
        footer_identity(path);
        manifest += std::to_string(i) + ':' + file_fingerprint(path) + '\n';
        auto& stats = result.daily_dialog[i];
        auto chains = read_daily_dialog(db, path, options.reader, splits[i], stats);
        for (auto& chain : chains) {
            const auto owner = source_owners.emplace(chain.original_key, i).first->second;
            if (chain.conversation.messages.empty()) continue;
            const auto spanish_key = conversation_fingerprint(chain.conversation);
            const auto existing = spanish_owners.find(spanish_key);
            if (owner != i || (existing != spanish_owners.end() && existing->second != i)) {
                ++stats.duplicates_across;
                continue;
            }
            if (existing != spanish_owners.end() || !used_sources.insert(chain.original_key).second) {
                ++stats.duplicates_within;
                continue;
            }
            spanish_owners.emplace(spanish_key, i);
            stats.turns_kept += chain.conversation.messages.size();
            manifest += spanish_key + '\n';
            destinations[i]->push_back(std::move(chain.conversation));
        }
        if (destinations[i]->empty()) throw std::invalid_argument("DailyDialog split has no recoverable pairs: " + path.string());
        result.stats.accepted += destinations[i]->size();
        result.stats.rejected += stats.unusable_chains;
        result.stats.duplicates += stats.duplicates_within + stats.duplicates_across;
    }
    result.fingerprint = content_fingerprint(manifest);
    return result;
#endif
}

ConversationDataset load_alia_parquet(const ConversationDatasetOptions& options) {
#ifndef MINI_GPT_ENABLE_PARQUET
    static_cast<void>(options);
    throw std::invalid_argument("Parquet disabled: configure MINI_GPT_ENABLE_PARQUET=ON with DuckDB");
#else
    if (!std::filesystem::is_directory(options.corpus) || !options.validation_corpus.empty() || !options.test_corpus.empty())
        throw std::invalid_argument("ALIA needs a directory of train Parquet shards and derives its own splits");
    if ((!options.reader.language.empty() && options.reader.language != "es") ||
        !std::isfinite(options.validation_ratio) || !std::isfinite(options.test_ratio) ||
        options.validation_ratio < 0 || options.test_ratio < 0 || options.validation_ratio + options.test_ratio >= 1)
        throw std::invalid_argument("ALIA requires language es and valid split ratios");
    std::vector<std::filesystem::path> paths;
    for (const auto& file : std::filesystem::directory_iterator(options.corpus))
        if (file.is_regular_file() && file.path().extension() == ".parquet" &&
            file.path().filename().string().starts_with("train-"))
            paths.push_back(file.path());
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) throw std::invalid_argument("No ALIA train-*.parquet shards found");
    ConversationDataset result;
    result.alia.shards = paths.size();
    Database db;
    std::vector<AliaRecord> records;
    std::unordered_map<std::string, std::size_t> prompts;
    std::unordered_map<std::string, std::string> ids;
    std::string manifest = "alia-sft-es-grouped-v1\n";
    for (const auto& path : paths) {
        manifest += path.filename().string() + ':' + footer_identity(path) + '\n';
        read_alia_shard(db, path, options.reader, result, records, prompts, ids);
    }
    partition_alia(records, options, result, manifest);
    result.fingerprint = content_fingerprint(manifest);
    return result;
#endif
}

ArticleDataset load_parquet_dataset(const ConversationDatasetOptions& options, const ParquetOptions& parquet) {
#ifndef MINI_GPT_ENABLE_PARQUET
    static_cast<void>(options); static_cast<void>(parquet);
    throw std::invalid_argument("Parquet disabled: configure MINI_GPT_ENABLE_PARQUET=ON with DuckDB");
#else
    if (parquet.text_column.empty() || !std::isfinite(options.validation_ratio) || !std::isfinite(options.test_ratio) ||
        options.validation_ratio < 0 || options.test_ratio < 0 || options.validation_ratio + options.test_ratio >= 1)
        throw std::invalid_argument("Invalid article columns/split ratios");
    const bool official = !options.validation_corpus.empty() || !options.test_corpus.empty();
    std::vector<std::pair<std::filesystem::path, DatasetSplit>> files{{options.corpus, official ? DatasetSplit::training : DatasetSplit::unspecified}};
    if (!options.validation_corpus.empty()) files.emplace_back(options.validation_corpus, DatasetSplit::validation);
    if (!options.test_corpus.empty()) files.emplace_back(options.test_corpus, DatasetSplit::test);
    ArticleDataset result;
    std::vector<Article> articles;
    std::map<std::string, std::pair<std::string, DatasetSplit>> seen_ids, seen_text;
    std::string manifest = "parquet-articles-v1\n";
    Database db;
    for (const auto& [path, split] : files) {
        manifest += std::filesystem::absolute(path).lexically_normal().string() + ":" + footer_identity(path) + "\n";
        const auto info = inspect(db, path);
        for (const auto& name : {parquet.text_column, parquet.id_column}) {
            if (name.empty()) continue;
            const auto column = std::find_if(info.columns.begin(), info.columns.end(), [&](const auto& c) { return c.name == name; });
            if (column == info.columns.end() || column->type != "VARCHAR")
                throw std::invalid_argument("Parquet column must exist and be VARCHAR: " + name);
        }
        std::string sql = "SELECT " + sql_quoted(parquet.text_column, '"');
        if (!parquet.id_column.empty()) sql += ", " + sql_quoted(parquet.id_column, '"');
        sql += " FROM " + source(path);
        Statement statement; Result stream;
        start_stream(db, sql, statement, stream);
        bool stopped = false;
        std::uint64_t row_index = 0;
        while (!stopped) {
            Chunk chunk{duckdb_fetch_chunk(stream.value)};
            if (!chunk.value) {
                if (const char* error = duckdb_result_error(&stream.value); error && *error) throw std::runtime_error(error);
                break;
            }
            ++result.chunks_read;
            for (idx_t row = 0; row < duckdb_data_chunk_get_size(chunk.value); ++row) {
                if (options.reader.max_records && row_index >= options.reader.max_records) { stopped = true; break; }
                ++row_index; ++result.rows_visited;
                bool valid;
                const auto text = text_at(chunk.value, 0, row, valid);
                std::string problem;
                if (!valid || text.empty()) problem = "NULL/empty article";
                else if (text.size() > options.reader.max_record_bytes) problem = "Article exceeds --max-record-bytes";
                else { try { static_cast<void>(utf8_codepoint_count(text)); } catch (const std::exception&) { problem = "Invalid UTF-8 article"; } }
                std::string id = path.filename().string() + ":" + std::to_string(row_index);
                if (problem.empty() && !parquet.id_column.empty()) {
                    const auto value = text_at(chunk.value, 1, row, valid);
                    if (!valid || value.empty()) problem = "NULL/empty article ID";
                    else id = value;
                }
                if (!problem.empty()) {
                    if (!options.reader.skip_invalid) throw std::invalid_argument(id + ": " + problem);
                    ++result.stats.rejected;
                    if (result.stats.diagnostics.size() < 20) result.stats.diagnostics.push_back(id + ": " + problem);
                    continue;
                }
                const auto fingerprint = content_fingerprint(text);
                if (!parquet.id_column.empty()) {
                    auto [it, inserted] = seen_ids.emplace(id, std::pair{fingerprint, split});
                    if (!inserted && it->second != std::pair{fingerprint, split})
                        throw std::invalid_argument("Article ID reused with different content/split: " + id);
                }
                const auto found = seen_text.find(fingerprint);
                if (found != seen_text.end()) {
                    if (found->second.second != split) throw std::invalid_argument("Duplicate article crosses official splits");
                    ++result.stats.duplicates; continue;
                }
                if (parquet.max_text_bytes && text.size() > parquet.max_text_bytes - result.text_bytes) {
                    result.budget_reached = true; stopped = true; break;
                }
                seen_text.emplace(fingerprint, std::pair{id, split});
                const auto source_text_begin = result.text_bytes;
                result.text_bytes += text.size(); ++result.stats.accepted;
                manifest += std::to_string(static_cast<int>(split)) + ":" + id + ":" + fingerprint + "\n";
                articles.push_back({std::move(id), std::string(text), split, source_text_begin});
                if (parquet.max_text_bytes && result.text_bytes == parquet.max_text_bytes) {
                    result.budget_reached = true; stopped = true; break;
                }
            }
        }
        if (result.budget_reached) break;
    }
    if (articles.empty()) throw std::invalid_argument("No articles selected (budget smaller than first article?)");
    if (!official) {
        std::vector<std::pair<std::string, std::size_t>> order;
        for (std::size_t i = 0; i < articles.size(); ++i)
            order.emplace_back(content_fingerprint(std::to_string(options.split_seed) + ":" + content_fingerprint(articles[i].text)), i);
        std::sort(order.begin(), order.end());
        const auto count = [&](double ratio) { return ratio == 0 || articles.size() < 2 ? std::size_t{0} :
            std::max<std::size_t>(1, static_cast<std::size_t>(articles.size() * ratio)); };
        const auto validation = count(options.validation_ratio), test = count(options.test_ratio);
        if (validation + test >= articles.size()) throw std::invalid_argument("Too few articles for splits");
        for (std::size_t i = 0; i < order.size(); ++i)
            articles[order[i].second].split = i < validation ? DatasetSplit::validation : i < validation + test ? DatasetSplit::test : DatasetSplit::training;
    }
    for (auto& article : articles) {
        manifest += std::to_string(static_cast<int>(article.split)) + ":" + content_fingerprint(article.text) + "\n";
        auto& destination = article.split == DatasetSplit::training ? result.training : article.split == DatasetSplit::validation ? result.validation : result.test;
        destination.push_back(std::move(article));
    }
    if (result.training.empty()) throw std::invalid_argument("No training articles selected");
    if (official && ((!options.validation_corpus.empty() && result.validation.empty()) || (!options.test_corpus.empty() && result.test.empty())))
        throw std::invalid_argument("Text budget exhausted before official held-out files; increase budget or use one unlabelled shard");
    result.fingerprint = content_fingerprint(manifest);
    return result;
#endif
}
std::vector<std::string> article_text_segments(std::span<const Article> articles) {
    std::vector<std::string> segments;
    for (const auto& article : articles) segments.push_back(article.text);
    return segments;
}
std::vector<TokenizedConversation> encode_articles(
    const BPETokenizer& tokenizer, std::span<const Article> articles, std::size_t workers) {
    if (workers > 1 && articles.size() >= 1024) {
        workers = std::min(workers, std::size_t{8});
        std::vector<std::future<std::vector<TokenizedConversation>>> jobs;
        for (std::size_t worker = 0; worker < workers; ++worker) {
            const auto begin = articles.size() * worker / workers;
            const auto end = articles.size() * (worker + 1) / workers;
            jobs.push_back(std::async(std::launch::async, [&tokenizer, part = articles.subspan(begin, end - begin)] {
                return encode_articles(tokenizer, part);
            }));
        }
        std::vector<TokenizedConversation> result;
        result.reserve(articles.size());
        for (auto& job : jobs) {
            auto part = job.get();
            result.insert(result.end(), std::make_move_iterator(part.begin()), std::make_move_iterator(part.end()));
        }
        return result;
    }
    std::vector<TokenizedConversation> result;
    result.reserve(articles.size());
    for (const auto& article : articles) {
        TokenizedConversation encoded;
        // END is both a document boundary/context token and a supervised terminator.
        encoded.ids.push_back(BPETokenizer::end_id);
        auto body = tokenizer.encode_text(article.text);
        encoded.ids.insert(encoded.ids.end(), body.begin(), body.end());
        encoded.ids.push_back(BPETokenizer::end_id);
        encoded.supervision.assign(encoded.ids.size(), 1);
        result.push_back(std::move(encoded));
    }
    return result;
}
void print_article_stats(std::ostream& out, const ArticleDataset& dataset) {
    out << "Articles train=" << dataset.training.size() << " validation=" << dataset.validation.size() << " test=" << dataset.test.size()
        << " text_bytes=" << dataset.text_bytes << " rows_visited=" << dataset.rows_visited << " chunks=" << dataset.chunks_read
        << " rejected=" << dataset.stats.rejected << " duplicates=" << dataset.stats.duplicates
        << " budget_reached=" << dataset.budget_reached << " fingerprint=" << dataset.fingerprint << '\n';
    for (const auto& diagnostic : dataset.stats.diagnostics) out << "  skipped: " << diagnostic << '\n';
}
}
