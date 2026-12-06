#ifndef MINI_GPT_CONVERSATION_HPP
#define MINI_GPT_CONVERSATION_HPP
#include "mini_gpt/bpe_tokenizer.hpp"
#include "mini_gpt/conversation_dataset.hpp"
#include <span>

namespace mini_gpt {
inline constexpr const char* conversation_template = "mini-gpt-chat-v1";
struct TokenizedConversation {
    std::vector<std::uint32_t> ids;
    std::vector<std::uint8_t> supervision; // Mask belongs to target IDs, not input positions.
};
std::vector<std::string> conversation_text_segments(std::span<const Conversation> conversations);
TokenizedConversation encode_conversation(
    const BPETokenizer& tokenizer, const Conversation& conversation, bool assistant_only = false);
std::vector<TokenizedConversation> encode_conversations(
    const BPETokenizer& tokenizer, std::span<const Conversation> conversations, bool assistant_only);
std::vector<std::uint32_t> encode_chat_turn(
    const BPETokenizer& tokenizer, const std::string& user, const std::string& system = {});
// History contains completed messages and the final user prompt.
std::vector<std::uint32_t> encode_chat_prefix(const BPETokenizer& tokenizer, std::span<const Message> history);
std::vector<std::uint32_t> encode_assistant_body(const BPETokenizer& tokenizer, const std::string& text);
// Reuse generated token IDs, preserving the exact context the model attended.
void append_generated_chat_turn(const BPETokenizer& tokenizer, std::vector<std::uint32_t>& context,
    std::span<const std::uint32_t> generated);
// Stable content/file identity used for splits and checkpoint compatibility (FNV-1a 64).
std::string content_fingerprint(std::string_view content);
std::string file_fingerprint(const std::filesystem::path& path);
std::string conversation_fingerprint(const Conversation& conversation);
}
#endif
