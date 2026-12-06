#include "mini_gpt/parquet_dataset.hpp"
#include "mini_gpt/data_loader.hpp"
#include <duckdb.h>
#include <chrono>
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
using namespace mini_gpt;
void check(bool value, const char* message) { if (!value) throw std::runtime_error(message); }
template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected rejection");
}
std::set<std::string> ids(const std::vector<Article>& articles) {
    std::set<std::string> result; for (const auto& a : articles) result.insert(a.id); return result;
}
struct Fixture {
    std::filesystem::path dir = std::filesystem::current_path() / ("parquet_fixture_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    duckdb_database db{}; duckdb_connection con{};
    Fixture() { std::filesystem::create_directory(dir); check(duckdb_open(nullptr, &db) == DuckDBSuccess, "open"); check(duckdb_connect(db, &con) == DuckDBSuccess, "connect"); }
    ~Fixture() { duckdb_disconnect(&con); duckdb_close(&db); }
    void query(const std::string& sql) {
        duckdb_result result{};
        const auto status = duckdb_query(con, sql.c_str(), &result);
        const std::string error = status == DuckDBSuccess ? "" : duckdb_result_error(&result);
        duckdb_destroy_result(&result); if (!error.empty()) throw std::runtime_error(error);
    }
    auto write(const std::string& name, const std::string& select) {
        auto path = dir / name;
        query("COPY (" + select + ") TO '" + path.generic_string() + "' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 2048)"); return path;
    }
};
void run() {
    Fixture f;
    ConversationDatasetOptions options;
    options.corpus = f.write("articles.parquet", "SELECT 'id-'||i id, 'Artículo en español ñ: '||i AS text, repeat('unused',10000) ignored FROM range(6000) t(i)");
    auto info = inspect_parquet(options.corpus);
    check(info.rows == 6000 && info.row_groups >= 2 && info.columns.size() == 3, "schema metadata");
    ParquetOptions parquet; parquet.id_column = "id"; parquet.max_text_bytes = 1500;
    options.validation_ratio = .2; options.test_ratio = .1;
    auto first = load_parquet_dataset(options, parquet), second = load_parquet_dataset(options, parquet);
    check(first.text_bytes <= 1500 && first.text_bytes > 1450 && first.budget_reached && first.chunks_read == 1, "bounded stream");
    check(first.rows_visited < 70 && first.stats.accepted + 1 == first.rows_visited, "stop before overflowing article");
    check(first.fingerprint == second.fingerprint && ids(first.training) == ids(second.training), "reproducibility");
    for (const auto& a : first.training) check(!ids(first.validation).contains(a.id) && !ids(first.test).contains(a.id), "article split overlap");
    options.split_seed = 123; auto different = load_parquet_dataset(options, parquet);
    check(first.fingerprint != different.fingerprint && ids(first.validation) != ids(different.validation), "seeded split");
    parquet.max_text_bytes = 1; rejects([&] { load_parquet_dataset(options, parquet); });
    parquet.max_text_bytes = 1500; parquet.text_column = "ignored\"; DROP TABLE x; --";
    rejects([&] { load_parquet_dataset(options, parquet); });
    parquet.text_column = "text"; options.reader.max_records = 5;
    check(load_parquet_dataset(options, parquet).stats.accepted == 5, "record limit");
    options.reader.max_records = 0; options.reader.max_record_bytes = 1;
    rejects([&] { load_parquet_dataset(options, parquet); });
    options.reader.max_record_bytes = 16000000;
    options.corpus = f.write("bad.parquet", "SELECT * FROM (VALUES ('a','hola'), ('b','hola'), ('c',NULL), ('d','')) t(id,text)");
    parquet.max_text_bytes = 0; options.validation_ratio = 0; options.test_ratio = 0;
    rejects([&] { load_parquet_dataset(options, parquet); });
    options.reader.skip_invalid = true;
    const auto bad = load_parquet_dataset(options, parquet);
    check(bad.stats.accepted == 1 && bad.stats.duplicates == 1 && bad.stats.rejected == 2, "invalid/duplicate rows");
    options.validation_corpus = f.write("val.parquet", "SELECT 'other' AS id, 'hola' AS text");
    rejects([&] { load_parquet_dataset(options, parquet); });
    options.validation_corpus = f.write("val2.parquet", "SELECT 'different' AS id, 'adiós' AS text");
    const auto official = load_parquet_dataset(options, parquet);
    check(official.training.size() == 1 && official.validation.size() == 1, "official split");
    options.validation_corpus.clear();
    options.corpus = f.write("wrong_type.parquet", "SELECT 123 AS text");
    rejects([&] { load_parquet_dataset(options, parquet); });
    options.corpus = f.write("odd_columns.parquet", "SELECT 'normal' AS \"words' and spaces\", 'literal <|end|> ñ' AS text");
    parquet.id_column = "words' and spaces";
    const auto literal = load_parquet_dataset(options, parquet);
    check(literal.training[0].id == "normal", "quoted identifier");
    BPETokenizer tokenizer(400); tokenizer.train_segments(article_text_segments(literal.training));
    auto encoded = encode_articles(tokenizer, literal.training);
    check(std::count(encoded[0].ids.begin(), encoded[0].ids.end(), BPETokenizer::end_id) == 2, "literal control token isolation");
    check(tokenizer.decode(std::span(encoded[0].ids).subspan(1,encoded[0].ids.size()-2)) == literal.training[0].text, "article roundtrip");
    auto expected_targets = encoded[0].ids.size() - 1;
    TextDataLoader loader(std::move(encoded), {}, 4, 2, 42, false);
    std::size_t targets = 0;
    while (auto batch = loader.next_batch()) targets += batch->supervised_tokens;
    check(targets == expected_targets, "overlap windows supervise each target exactly once");
    std::cout << "Parquet streaming, projection, limits, schema, UTF-8, deduplication and split tests passed\n";
}
void test_daily_dialog() {
    Fixture f;
    ConversationDatasetOptions options;
    options.reader.dataset_schema = "dailydialog-es";
    options.corpus = f.write("daily_train.parquet", R"(
        SELECT * FROM (VALUES
            ('Hello my friend . ', 'Hola amigo de aquí.'),
            ('Hello my friend .  |  What time is it ? ', 'Hola colega de aquí. ¿Qué hora es?'),
            ('Hello my friend .  |  What time is it ?  |  It is noon . ', 'Hola colega de aquí. ¿Qué hora es? Es mediodía.'),
            ('Hello my friend .  |  What time is it ?  |  It is noon .  |  Have a nice day . ', NULL),
            ('Hello . ', 'Hola.'),
            ('Hello .  |  Please come in . ', 'Hola.'),
            ('See you . ', 'Hasta pronto.'),
            ('See you .  |  Take care . ', 'Hasta pronto. Cuídate.')
        ) t(dialog,dialog_es))");
    options.validation_corpus = f.write("daily_validation.parquet", R"(
        SELECT * FROM (VALUES
            ('Is it raining ? ', '¿Está lloviendo?'),
            ('Is it raining ?  |  Not yet . ', '¿Está lloviendo? Todavía no.'),
            ('Is it raining ?  |  Not yet .  |  Let us wait . ', '¿Está lloviendo? Todavía no. Esperemos.')
        ) t(dialog,dialog_es))");
    options.test_corpus = f.write("daily_test.parquet", R"(
        SELECT * FROM (VALUES
            ('See you . ', 'Nos vemos.'),
            ('See you .  |  Take care . ', 'Nos vemos. Cuídate.')
        ) t(dialog,dialog_es))");
    const auto first = load_conversation_dataset(options);
    check(first.training.size() == 1 && first.validation.size() == 1 && first.test.size() == 1, "DailyDialog official splits");
    check(first.training[0].messages == std::vector<Message>{
        {MessageRole::user, "Hola amigo de aquí."}, {MessageRole::assistant, "¿Qué hora es?"}}, "DailyDialog fuzzy suffix and contiguous text");
    const auto &train = first.daily_dialog[0], &validation = first.daily_dialog[1];
    check(train.rows == 8 && train.chains == 3 && train.missing_translations == 1 && train.truncated_chains == 1 &&
        train.unusable_chains == 1 && train.duplicates_across == 1 && train.turns_kept == 2, "DailyDialog train statistics");
    check(validation.odd_endings == 1 && validation.turns_kept == 2 && validation.truncated_chains == 0, "DailyDialog odd ending");
    check(first.fingerprint == load_conversation_dataset(options).fingerprint, "DailyDialog deterministic fingerprint");
    options.reader.max_records = 1;
    check(load_conversation_dataset(options).daily_dialog[0].rows == 4, "DailyDialog limit must preserve entire chains");
    options.reader.max_records = 0;
    options.corpus = f.write("daily_broken.parquet", R"(
        SELECT * FROM (VALUES ('First . ', 'Primero.'), ('Wrong .  |  Second . ', 'Distinto. Segundo.')) t(dialog,dialog_es))");
    rejects([&] { load_conversation_dataset(options); });
    options.corpus = options.test_corpus;
    rejects([&] { load_conversation_dataset(options); });
}

void test_alia() {
    Fixture f;
    f.write("train-00000.parquet", R"(
        SELECT 'example-'||i id, 'qa' task, 'es' lang, 'fixture' dataset_name,
            [struct_pack(content := CASE WHEN i=2 THEN 'Resuelve esta ecuación diferencial' ELSE 'Pregunta '||i END, role := 'user'),
             struct_pack(content := CASE WHEN i<2 THEN 'Una respuesta suficientemente larga para vincular estos ejemplos.' ELSE 'Respuesta '||i END, role := 'assistant')] messages
        FROM range(24) t(i))");
    f.write("train-00001.parquet", R"(
        SELECT id, task, lang, 'fixture' dataset_name,
            CASE WHEN id='longer' THEN [
                struct_pack(content := '  PREGUNTA  0  ', role := 'user'),
                struct_pack(content := 'Una respuesta suficientemente larga para vincular estos ejemplos.', role := 'assistant'),
                struct_pack(content := '¿Y si cambio un detalle?', role := 'user'),
                struct_pack(content := 'Depende de cuál cambies.', role := 'assistant')]
            ELSE [struct_pack(content := '¿Dos más tres? '||id, role := 'user'),
                  struct_pack(content := 'Cinco.', role := 'assistant')] END messages
        FROM (VALUES ('longer','multi-turn','es'), ('simple','chat','es'), ('math','math','es'),
                    ('foreign','chat','en-es'), ('identity','identity','es')) v(id,task,lang))");
    ConversationDatasetOptions options;
    options.corpus = f.dir;
    options.reader.dataset_schema = "alia-sft";
    options.reader.language = "es";
    options.validation_ratio = options.test_ratio = .05;
    const auto data = load_conversation_dataset(options);
    check(data.training.size() == 22 && data.validation.size() == 1 && data.test.size() == 1, "ALIA default quotas");
    check(data.alia.shards == 2 && data.alia.source_rows == 29 && data.alia.spanish_rows == 28 &&
        data.alia.labelled_math == 1 && data.alia.other_tasks == 1 && data.alia.residual_math == 1 &&
        data.alia.prompt_duplicates == 1 && data.alia.groups == 23 && data.alia.multi_turn == 1, "ALIA selection counters");
    const Conversation *longer = nullptr, *linked = nullptr;
    for (const auto* records : {&data.training, &data.validation, &data.test}) {
        for (const auto& conversation : *records) {
            check(conversation.id != "foreign" && conversation.id != "identity" && conversation.id != "math" &&
                conversation.id != "example-0" && conversation.id != "example-2", "Excluded ALIA row retained");
            if (conversation.id == "longer") longer = &conversation;
            if (conversation.id == "example-1") linked = &conversation;
        }
    }
    check(longer && linked && longer->messages.size() == 4 && longer->split == linked->split &&
        longer->group_id == linked->group_id, "ALIA must prefer multiturn and keep overlapping turns in one split");
    check(data.fingerprint == load_conversation_dataset(options).fingerprint, "ALIA deterministic fingerprint");
    options.split_seed = 123;
    check(data.fingerprint != load_conversation_dataset(options).fingerprint, "ALIA split seed ignored");
}
}
int main(int argc, char** argv) {
    try {
        if (argc == 3 && (std::string_view(argv[1]) == "--fixture" || std::string_view(argv[1]) == "--fixture-changed")) {
            if (std::filesystem::exists(argv[2])) throw std::invalid_argument("Fixture already exists");
            Fixture f;
            f.write(std::filesystem::absolute(argv[2]).string(),
                "SELECT 'id-'||i AS id, '" + std::string(std::string_view(argv[1]) == "--fixture" ? "Artículo" : "Modificado") +
                " de prueba en español número '||i||repeat(' texto',15) AS text FROM range(60) t(i)");
        } else { run(); test_daily_dialog(); test_alia(); }
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
