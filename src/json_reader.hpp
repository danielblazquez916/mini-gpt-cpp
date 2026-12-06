#ifndef MINI_GPT_JSON_READER_HPP
#define MINI_GPT_JSON_READER_HPP

#include <cstddef>
#include <istream>
#include <map>
#include <string>
#include <vector>

namespace mini_gpt::detail {

struct JsonValue {
    enum class Kind { null_value, string, number, boolean, array, object };
    Kind kind = Kind::null_value;
    std::string text;
    std::vector<JsonValue> array;
    std::map<std::string, JsonValue> object;
    const JsonValue* path(const std::string& keys) const;
};

// Strict JSON grammar, Unicode surrogate decoding, bounded nesting and record size.
class JsonReader {
public:
    JsonReader(std::istream& stream, std::size_t limit) : stream_(stream), limit_(limit) {}
    int peek();
    bool take(char character);
    void expect(char character);
    JsonValue value(std::size_t depth = 0);
    void reset_limit() { used_ = 0; }
private:
    int get();
    std::string string();
    unsigned hex4();
    std::istream& stream_;
    std::size_t limit_;
    std::size_t used_ = 0;
};

} // namespace mini_gpt::detail
#endif
