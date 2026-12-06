#include "oasst2_reader.hpp"
#include "mini_gpt/data_loader.hpp"
#include <set>
#include <stdexcept>

namespace mini_gpt::detail {
namespace {
const std::string& field(const JsonValue& node, const char* key) {
    const auto* value=node.path(key);
    if(!value || value->kind!=JsonValue::Kind::string || value->text.empty())
        throw std::invalid_argument(std::string("OASST2 missing/non-string field: ")+key);
    return value->text;
}
bool flag(const JsonValue& node,const char* key,bool fallback) {
    const auto* value=node.path(key);
    if(!value || value->kind==JsonValue::Kind::null_value)return fallback;
    if(value->kind!=JsonValue::Kind::boolean)throw std::invalid_argument(std::string("OASST2 invalid boolean: ")+key);
    return value->text=="true";
}
struct Node {
    std::string id, language;
    Message message;
    bool quality;
    std::vector<Node> replies;
};
Node parse(const JsonValue& value,const std::string& parent,std::set<std::string>& seen,DatasetReadStats& stats) {
    if(value.kind!=JsonValue::Kind::object)throw std::invalid_argument("OASST2 message must be an object");
    Node result;result.id=field(value,"message_id");
    if(!seen.insert(result.id).second)throw std::invalid_argument("OASST2 duplicate message_id in tree");
    const auto* link=value.path("parent_id");
    if(!link || (parent.empty()?link->kind!=JsonValue::Kind::null_value:
        link->kind!=JsonValue::Kind::string || link->text!=parent))
        throw std::invalid_argument("OASST2 parent_id does not match containing branch");
    const auto role=field(value,"role");
    if(role!="prompter" && role!="assistant")throw std::invalid_argument("OASST2 unknown role: "+role);
    result.message.role=role=="prompter"?MessageRole::user:MessageRole::assistant;
    result.language=field(value,"lang");++stats.nodes;++stats.languages[result.language];
    result.quality=!flag(value,"deleted",false) && flag(value,"review_result",true);
    const auto* text=value.path("text");
    if(!text || text->kind!=JsonValue::Kind::string || text->text.empty()) {
        if(result.quality)throw std::invalid_argument("OASST2 missing/empty message text");
    } else {result.message.content=text->text;static_cast<void>(utf8_codepoint_count(result.message.content));}
    const auto* replies=value.path("replies");
    if(!replies || replies->kind!=JsonValue::Kind::array)throw std::invalid_argument("OASST2 missing replies array");
    for(const auto& child:replies->array) {
        auto next=parse(child,result.id,seen,stats);
        if(next.message.role==result.message.role)throw std::invalid_argument("OASST2 roles do not alternate along parent edges");
        result.replies.push_back(std::move(next));
    }
    return result;
}
bool visit(const Node& node,const std::string& language,Conversation& path,
    std::vector<Conversation>& result,DatasetReadStats& stats) {
    if(node.language!=language){++stats.language_pruned;return false;}
    if(!node.quality){++stats.quality_pruned;return false;}
    path.messages.push_back(node.message);path.message_ids.push_back(node.id);
    bool extended=false;
    for(const auto& reply:node.replies)extended=visit(reply,language,path,result,stats)||extended;
    if(!extended && node.message.role==MessageRole::assistant) {
        path.id=path.group_id+"/"+node.id;
        validate_conversation(path);result.push_back(path);extended=true;
    }
    path.messages.pop_back();path.message_ids.pop_back();return extended;
}
}
std::vector<Conversation> oasst2_conversations(const JsonValue& tree,const std::string& language,
    DatasetReadStats& stats) {
    if(language.empty())throw std::invalid_argument("OASST2 requires a language filter");
    Conversation path;path.group_id=field(tree,"message_tree_id");
    const auto* prompt=tree.path("prompt");if(!prompt)throw std::invalid_argument("OASST2 missing prompt");
    std::set<std::string> seen;auto root=parse(*prompt,"",seen,stats);
    if(root.message.role!=MessageRole::user)throw std::invalid_argument("OASST2 root must be prompter");
    ++stats.trees;std::vector<Conversation> result;visit(root,language,path,result,stats);
    if(!result.empty())++stats.usable_trees;return result;
}
}
