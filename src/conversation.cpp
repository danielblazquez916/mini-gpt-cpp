#include "mini_gpt/conversation.hpp"
#include "mini_gpt/data_loader.hpp"
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace mini_gpt {
namespace {
constexpr std::uint64_t hash_basis = 14695981039346656037ULL;
void update(std::uint64_t& hash, std::string_view bytes) {
    for (unsigned char byte : bytes) { hash ^= byte; hash *= 1099511628211ULL; }
}
std::string hexadecimal(std::uint64_t hash) {
    std::ostringstream out; out << std::hex << std::setw(16) << std::setfill('0') << hash;
    return out.str();
}
std::string body(const Message& message) {
    return std::string(" ") + (message.role == MessageRole::system ? "[system]\n" : "") + message.content + " ";
}
void append_text(TokenizedConversation& result, const BPETokenizer& tokenizer,
    const std::string& text, bool supervised) {
    auto ids = tokenizer.encode_text(text);
    result.ids.insert(result.ids.end(), ids.begin(), ids.end());
    result.supervision.insert(result.supervision.end(), ids.size(), supervised ? 1 : 0);
}
void control(TokenizedConversation& result, std::uint32_t id, bool supervised) {
    result.ids.push_back(id); result.supervision.push_back(supervised ? 1 : 0);
}
void append_message(TokenizedConversation& result, const BPETokenizer& tokenizer,
    const Message& message, bool assistant_only) {
    static_cast<void>(utf8_codepoint_count(message.content));
    const bool assistant = message.role == MessageRole::assistant;
    control(result, assistant ? BPETokenizer::assistant_id : BPETokenizer::user_id, !assistant_only);
    append_text(result, tokenizer, body(message), !assistant_only || assistant);
    control(result, BPETokenizer::eot_id, !assistant_only || assistant);
    append_text(result, tokenizer, "\n", !assistant_only);
}
}
std::string content_fingerprint(std::string_view content) {
    std::uint64_t hash = hash_basis; update(hash, content); return hexadecimal(hash);
}
std::string file_fingerprint(const std::filesystem::path& path) {
    std::ifstream stream(path, std::ios::binary);
    if (!stream) throw std::runtime_error("Cannot fingerprint file: " + path.string());
    std::uint64_t hash = hash_basis;
    char buffer[65536];
    while (stream.read(buffer, sizeof(buffer)) || stream.gcount() != 0)
        update(hash, std::string_view(buffer, static_cast<std::size_t>(stream.gcount())));
    if (stream.bad()) throw std::runtime_error("File fingerprint read failed");
    return hexadecimal(hash);
}
std::string conversation_fingerprint(const Conversation& conversation) {
    std::uint64_t hash = hash_basis;
    for (const auto& message : conversation.messages) {
        update(hash, std::to_string(static_cast<int>(message.role)) + ":" + std::to_string(message.content.size()) + ":");
        update(hash, message.content);
    }
    return hexadecimal(hash);
}
std::vector<std::string> conversation_text_segments(std::span<const Conversation> conversations) {
    std::vector<std::string> segments;
    for (const auto& conversation : conversations) {
        for (const auto& message : conversation.messages) segments.push_back(body(message));
    }
    if (!segments.empty()) segments.push_back("\n");
    return segments;
}
TokenizedConversation encode_conversation(const BPETokenizer& tokenizer,
    const Conversation& conversation, bool assistant_only) {
    validate_conversation(conversation);
    TokenizedConversation result;
    for (const auto& message : conversation.messages) append_message(result, tokenizer, message, assistant_only);
    control(result, BPETokenizer::end_id, true);
    return result;
}
std::vector<TokenizedConversation> encode_conversations(const BPETokenizer& tokenizer,
    std::span<const Conversation> conversations, bool assistant_only) {
    std::vector<TokenizedConversation> result;
    result.reserve(conversations.size());
    for (const auto& conversation : conversations)
        result.push_back(encode_conversation(tokenizer, conversation, assistant_only));
    return result;
}
std::vector<std::uint32_t> encode_chat_turn(const BPETokenizer& tokenizer,
    const std::string& user, const std::string& system) {
    std::vector<Message> messages;
    if (!system.empty()) messages.push_back({MessageRole::system, system});
    messages.push_back({MessageRole::user, user});
    return encode_chat_prefix(tokenizer, messages);
}
std::vector<std::uint32_t> encode_chat_prefix(const BPETokenizer& tokenizer, std::span<const Message> history) {
    if (history.empty() || history.back().role != MessageRole::user)
        throw std::invalid_argument("A chat prompt must end in a user turn");
    TokenizedConversation result;
    for (const auto& message : history) append_message(result, tokenizer, message, false);
    control(result, BPETokenizer::assistant_id, false);
    return result.ids;
}
std::vector<std::uint32_t> encode_assistant_body(const BPETokenizer& tokenizer, const std::string& text) {
    return tokenizer.encode_text(body({MessageRole::assistant, text}));
}
void append_generated_chat_turn(const BPETokenizer& tokenizer, std::vector<std::uint32_t>& context,
    std::span<const std::uint32_t> generated) {
    if (!generated.empty() && generated.back() == BPETokenizer::end_id) {
        context.clear();
        return;
    }
    context.insert(context.end(), generated.begin(), generated.end());
    if (generated.empty() || generated.back() != BPETokenizer::eot_id)
        context.push_back(BPETokenizer::eot_id);
    const auto newline = tokenizer.encode_text("\n");
    context.insert(context.end(), newline.begin(), newline.end());
}
}
