#include "mini_gpt/conversation_dataset.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition) { if (!condition) throw std::runtime_error("Check failed"); }
template<class F> void rejects(F function) {
    try { function(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected rejection");
}
struct Fixture {
    std::filesystem::path directory = std::filesystem::temp_directory_path() /
        ("mini_gpt_conversations_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    Fixture() { if (!std::filesystem::create_directory(directory)) throw std::runtime_error("Temporary directory exists"); }
    ~Fixture() { std::error_code error; std::filesystem::remove_all(directory, error); }
    std::filesystem::path write(const std::string& name, const std::string& content) {
        auto path = directory / name;
        std::ofstream out(path, std::ios::binary); out << content; return path;
    }
};
const std::string record = R"({"id":"one","messages":[{"role":"system","content":"Espa\u00f1ol"},{"role":"user","content":"Hola\n\ud83d\ude00"},{"role":"assistant","content":"S\u00ed"}],"metadata":{"split":"train","score":1.2e-3,"ok":true,"extra":null}})";
std::vector<mini_gpt::Conversation> read(const std::filesystem::path& path,
    mini_gpt::DatasetReadOptions options = {}) {
    std::vector<mini_gpt::Conversation> result;
    mini_gpt::read_conversations(path, options, [&](auto&& item) { result.push_back(std::move(item)); });
    return result;
}
void reader_tests() {
    Fixture f;
    auto lines = f.write("data.jsonl", "\xef\xbb\xbf" + record + "\r\n\n" + record + "\n");
    auto values = read(lines);
    check(values.size() == 2);
    check(values[0].id == "one" && values[0].split == mini_gpt::DatasetSplit::training);
    check(values[0].messages[0].content == "Espa\xc3\xb1ol");
    check(values[0].messages[1].content == "Hola\n\xf0\x9f\x98\x80");
    check(read(f.write("array.json", "[\n" + record + ",\n" + record + "\n]")).size() == 2);
    check(read(f.write("single.json", record)).size() == 1);
    mini_gpt::DatasetReadOptions options;
    options.schema.records_key = "rows";
    check(read(f.write("envelope.json", "{\"other\":0,\"rows\":[" + record + "]}"), options).size() == 1);
    options = {};
    options.schema.messages_key = "dialog.turns";
    options.schema.role_key = "from";
    options.schema.content_key = "value";
    options.schema.roles = {{"human", mini_gpt::MessageRole::user}, {"gpt", mini_gpt::MessageRole::assistant}};
    check(read(f.write("custom.json", R"({"dialog":{"turns":[{"from":"human","value":"a"},{"from":"gpt","value":"b"}]}})"), options).size() == 1);
    options = {};
    auto bad = f.write("invalid.jsonl", "{bad}\n{\"messages\":[]}\n" + record + "\n");
    rejects([&] { read(bad); });
    options.skip_invalid = true;
    std::size_t accepted = 0;
    const auto stats = mini_gpt::read_conversations(bad, options, [&](auto&&) { ++accepted; });
    check(accepted == 1 && stats.rejected == 2 && stats.diagnostics.size() == 2);
    options = {};
    options.max_records = 1;
    check(read(lines, options).size() == 1);
    options.max_records = 0;
    options.max_record_bytes = 20;
    rejects([&] { read(lines, options); });
    options.max_record_bytes = record.size() + 20;
    std::string many = "[";
    for (int i = 0; i < 100; ++i) many += (i ? "," : "") + record;
    many += "]";
    check(read(f.write("incremental.json", many), options).size() == 100);
    options = {};
    const auto nested = "{\"messages\":[],\"extra\":" + std::string(70, '[') + "0" + std::string(70, ']') + "}";
    rejects([&] { read(f.write("deep.json", nested)); });
    for (const auto& text : std::vector<std::string>{"[" + record + ",]", "[" + record + "]true", "[01]",
        std::string(R"({"messages":[],"messages":[]})"),
        std::string(R"({"x":"\ud800","messages":[]})"),
        std::string(R"({"x":"\udc00","messages":[]})"),
        std::string(R"({"x":"\q","messages":[]})")}) {
        rejects([&] { read(f.write("malformed.json", text)); });
    }
    auto invalid_utf8 = record;
    invalid_utf8.insert(invalid_utf8.find("Espa"), 1, static_cast<char>(0xff));
    rejects([&] { read(f.write("utf8.json", invalid_utf8)); });
    for (const auto& messages : {
        R"([{"role":"user","content":"a"}])",
        R"([{"role":"assistant","content":"a"}])",
        R"([{"role":"tool","content":"a"}])",
        R"([{"role":"user","content":"a"},{"role":"assistant","content":""}])",
        R"([{"role":"user","content":"a"},{"role":"system","content":"s"},{"role":"assistant","content":"b"}])"}) {
        rejects([&] { read(f.write("incomplete.json", "{\"messages\":" + std::string(messages) + "}")); });
    }
    std::cout << "[PASS] incremental JSON/JSONL, schemas, Unicode, limits, invalid records and roles\n";
}
}
int main() {
    try { reader_tests(); return 0; }
    catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
}
