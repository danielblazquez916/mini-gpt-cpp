#ifndef MINI_GPT_OASST2_READER_HPP
#define MINI_GPT_OASST2_READER_HPP
#include "mini_gpt/conversation_dataset.hpp"
#include "json_reader.hpp"
namespace mini_gpt::detail {
// Validate a complete tree before returning any paths; never cross a pruned node.
std::vector<Conversation> oasst2_conversations(const JsonValue& tree, const std::string& language,
    DatasetReadStats& stats);
}
#endif
