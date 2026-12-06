#include "json_reader.hpp"
#include "mini_gpt/data_loader.hpp"

#include <stdexcept>

namespace mini_gpt::detail {
namespace {
[[noreturn]] void invalid() { throw std::invalid_argument("Invalid JSON syntax"); }
bool digit(int c) { return c >= '0' && c <= '9'; }
void utf8(std::string& out, unsigned cp) {
    if (cp <= 0x7f) out += static_cast<char>(cp);
    else if (cp <= 0x7ff) {
        out += static_cast<char>(0xc0 | (cp >> 6));
        out += static_cast<char>(0x80 | (cp & 63));
    } else if (cp <= 0xffff) {
        out += static_cast<char>(0xe0 | (cp >> 12));
        out += static_cast<char>(0x80 | ((cp >> 6) & 63));
        out += static_cast<char>(0x80 | (cp & 63));
    } else {
        out += static_cast<char>(0xf0 | (cp >> 18));
        out += static_cast<char>(0x80 | ((cp >> 12) & 63));
        out += static_cast<char>(0x80 | ((cp >> 6) & 63));
        out += static_cast<char>(0x80 | (cp & 63));
    }
}
}

const JsonValue* JsonValue::path(const std::string& keys) const {
    if (keys.empty()) return nullptr;
    const JsonValue* current = this;
    std::size_t start = 0;
    while (true) {
        const auto end = keys.find('.', start);
        const auto key = keys.substr(start, end == std::string::npos ? end : end - start);
        const auto it = current->object.find(key);
        if (current->kind != Kind::object || it == current->object.end()) return nullptr;
        current = &it->second;
        if (end == std::string::npos) return current;
        start = end + 1;
    }
}

int JsonReader::get() {
    if (++used_ > limit_) throw std::invalid_argument("JSON record exceeds max-record-bytes");
    const int c = stream_.get();
    if (c == EOF) invalid();
    return c;
}
int JsonReader::peek() {
    while (true) {
        const int c = stream_.peek();
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') return c;
        get();
    }
}
bool JsonReader::take(char c) {
    if (peek() != c) return false;
    get();
    return true;
}
void JsonReader::expect(char c) { if (!take(c)) invalid(); }
unsigned JsonReader::hex4() {
    unsigned value = 0;
    for (int i = 0; i < 4; ++i) {
        const int c = get();
        value <<= 4;
        if (c >= '0' && c <= '9') value += c - '0';
        else if (c >= 'a' && c <= 'f') value += c - 'a' + 10;
        else if (c >= 'A' && c <= 'F') value += c - 'A' + 10;
        else invalid();
    }
    return value;
}
std::string JsonReader::string() {
    if (get() != '"') invalid();
    std::string out;
    while (true) {
        int c = get();
        if (c == '"') break;
        if (c < 32) invalid();
        if (c != '\\') { out += static_cast<char>(c); continue; }
        c = get();
        switch (c) {
        case '"': out += '"'; break;
        case '\\': out += '\\'; break;
        case '/': out += '/'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'n': out += '\n'; break;
        case 'r': out += '\r'; break;
        case 't': out += '\t'; break;
        case 'u': {
            unsigned cp = hex4();
            if (cp >= 0xd800 && cp <= 0xdbff) {
                if (get() != '\\' || get() != 'u') invalid();
                const unsigned low = hex4();
                if (low < 0xdc00 || low > 0xdfff) invalid();
                cp = 0x10000 + ((cp - 0xd800) << 10) + low - 0xdc00;
            } else if (cp >= 0xdc00 && cp <= 0xdfff) invalid();
            utf8(out, cp);
            break;
        }
        default: invalid();
        }
    }
    static_cast<void>(utf8_codepoint_count(out));
    return out;
}
JsonValue JsonReader::value(std::size_t depth) {
    if (depth > 64) throw std::invalid_argument("JSON nesting exceeds 64");
    JsonValue result;
    const int c = peek();
    if (c == '"') { result.kind = JsonValue::Kind::string; result.text = string(); }
    else if (take('[')) {
        result.kind = JsonValue::Kind::array;
        if (!take(']')) {
            do { result.array.push_back(value(depth + 1)); } while (take(','));
            expect(']');
        }
    } else if (take('{')) {
        result.kind = JsonValue::Kind::object;
        if (!take('}')) {
            do {
                if (peek() != '"') invalid();
                auto key = string();
                expect(':');
                if (!result.object.emplace(std::move(key), value(depth + 1)).second)
                    throw std::invalid_argument("Duplicate JSON object key");
            } while (take(','));
            expect('}');
        }
    } else if (c == '-' || digit(c)) {
        result.kind = JsonValue::Kind::number;
        if (stream_.peek() == '-') result.text += static_cast<char>(get());
        if (stream_.peek() == '0') result.text += static_cast<char>(get());
        else {
            if (!digit(stream_.peek())) invalid();
            while (digit(stream_.peek())) result.text += static_cast<char>(get());
        }
        if (stream_.peek() == '.') {
            result.text += static_cast<char>(get());
            if (!digit(stream_.peek())) invalid();
            while (digit(stream_.peek())) result.text += static_cast<char>(get());
        }
        if (stream_.peek() == 'e' || stream_.peek() == 'E') {
            result.text += static_cast<char>(get());
            if (stream_.peek() == '+' || stream_.peek() == '-') result.text += static_cast<char>(get());
            if (!digit(stream_.peek())) invalid();
            while (digit(stream_.peek())) result.text += static_cast<char>(get());
        }
    } else {
        const std::string literal = c == 'n' ? "null" : c == 't' ? "true" : c == 'f' ? "false" : "";
        if (literal.empty()) invalid();
        for (char expected : literal) if (get() != expected) invalid();
        result.kind = c == 'n' ? JsonValue::Kind::null_value : JsonValue::Kind::boolean;
        result.text = literal;
    }
    return result;
}
} // namespace mini_gpt::detail
