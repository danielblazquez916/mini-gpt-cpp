#include "mini_gpt/tsv_dataset.hpp"
#include "mini_gpt/data_loader.hpp"
#include <algorithm>
#include <fstream>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <unordered_map>

namespace mini_gpt {
namespace {
// A syntax error is fatal even with skip_invalid: a damaged quote makes the
// boundary of the next logical record ambiguous. Semantic errors can be skipped.
class Records {
    std::ifstream in_;
    std::size_t limit_;
public:
    Records(const std::filesystem::path& path, std::size_t limit):in_(path,std::ios::binary),limit_(limit) {
        if(!in_)throw std::invalid_argument("Cannot open TSV: "+path.string());
        char bom[3]{};in_.read(bom,3);
        if(in_.gcount()!=3 || std::string_view(bom,3)!="\xef\xbb\xbf") {in_.clear();in_.seekg(0);}
    }
    std::optional<std::vector<std::string>> next() {
        enum class State {start,plain,quoted,closed};State state=State::start;
        std::vector<std::string> fields(1);std::size_t bytes=0;
        while(true) {
            const int c=in_.get();
            if(c==std::char_traits<char>::eof()) {
                if(in_.bad())throw std::runtime_error("TSV read error");
                if(state==State::quoted)throw std::invalid_argument("TSV unterminated quoted field");
                if(!bytes)return std::nullopt;
                return fields;
            }
            if(++bytes>limit_)throw std::invalid_argument("TSV logical record exceeds --max-record-bytes");
            if(state==State::quoted) {
                if(c=='"')state=State::closed;else fields.back().push_back(static_cast<char>(c));
            } else if(state==State::closed && c=='"') {fields.back().push_back('"');state=State::quoted;}
            else if(c=='\t') {fields.emplace_back();state=State::start;}
            else if(c=='\n' || c=='\r') {
                if(c=='\r' && in_.peek()=='\n')in_.get();
                return fields;
            } else if(state==State::closed)throw std::invalid_argument("TSV unexpected character after closing quote");
            else if(c=='"') {
                if(state!=State::start)throw std::invalid_argument("TSV quote in unquoted field");
                state=State::quoted;
            } else {fields.back().push_back(static_cast<char>(c));state=State::plain;}
        }
    }
};
bool space(unsigned char c){return c==' '||c=='\t'||c=='\r'||c=='\n'||c=='\v'||c=='\f';}
// Conservative identity: collapse ASCII whitespace, preserving case, accents,
// punctuation and all other UTF-8 bytes. The model still receives original text.
std::string canonical(std::string_view text) {
    std::string key;bool pending=false;
    for(unsigned char c:text) {
        if(space(c)){pending=!key.empty();continue;}
        if(pending)key+=' ';
        pending=false;key+=static_cast<char>(c);
    }
    return key;
}
struct Row {std::string id,text,label,key;std::size_t split;bool keep=true;};
}
TsvDataset load_tsv_dataset(const ConversationDatasetOptions& options,const TsvOptions& tsv) {
    if(options.corpus.empty()||options.validation_corpus.empty()||options.test_corpus.empty())
        throw std::invalid_argument("TSV requires training --corpus, --validation-corpus and --test-corpus (official splits)");
    if(tsv.labels.empty()||tsv.text_column.empty()||tsv.id_column.empty()||tsv.label_column.empty())
        throw std::invalid_argument("TSV columns and selected labels must be nonempty");
    if(tsv.duplicates!="error"&&tsv.duplicates!="holdout-first")throw std::invalid_argument("Invalid TSV duplicate policy");
    TsvDataset result;auto& docs=result.documents;std::vector<Row> rows;
    const std::array paths={options.corpus,options.validation_corpus,options.test_corpus};
    std::string identity="tsv-quoted-official-v1\n"+tsv.text_column+"\n"+tsv.id_column+"\n"+tsv.label_column+"\n"+tsv.duplicates+"\n";
    for(const auto& label:tsv.labels)identity+=label+"\n";
    for(std::size_t split=0;split<paths.size();++split) {
        identity+=file_fingerprint(paths[split])+"\n";
        Records reader(paths[split],options.reader.max_record_bytes);const auto header=reader.next();
        if(!header)throw std::invalid_argument("Empty TSV file");
        std::map<std::string,std::size_t> columns;
        for(std::size_t i=0;i<header->size();++i) {
            static_cast<void>(utf8_codepoint_count((*header)[i]));
            if((*header)[i].empty()||!columns.emplace((*header)[i],i).second)throw std::invalid_argument("TSV duplicate/empty header");
        }
        for(const auto* name:{&tsv.text_column,&tsv.id_column,&tsv.label_column})
            if(!columns.contains(*name))throw std::invalid_argument("TSV missing column: "+*name);
        auto& stats=result.splits[split];
        while(!options.reader.max_records||stats.rows<options.reader.max_records) {
            const auto record=reader.next();if(!record)break;
            ++stats.rows;++docs.rows_visited;
            try {
                if(record->size()!=header->size())throw std::invalid_argument("TSV field count differs from header");
                for(const auto& field:*record)static_cast<void>(utf8_codepoint_count(field));
                Row row{(*record)[columns.at(tsv.id_column)],(*record)[columns.at(tsv.text_column)],(*record)[columns.at(tsv.label_column)],{},split};
                row.key=canonical(row.text);
                if(canonical(row.id).empty()||canonical(row.label).empty()||row.key.empty())throw std::invalid_argument("TSV empty id, text or label");
                ++stats.labels[row.label];rows.push_back(std::move(row));
            } catch(const std::invalid_argument& error) {
                ++stats.invalid;++docs.stats.rejected;
                const auto diagnostic=paths[split].string()+" record "+std::to_string(stats.rows)+": "+error.what();
                if(!options.reader.skip_invalid)throw std::invalid_argument(diagnostic);
                if(docs.stats.diagnostics.size()<20)docs.stats.diagnostics.push_back(diagnostic);
            }
        }
    }
    for(const auto& label:tsv.labels)
        if(!result.splits[0].labels.contains(label))throw std::invalid_argument("Selected TSV label absent from training: "+label);
    // Process holdouts first. Nothing is moved into another official split.
    std::unordered_map<std::string,std::size_t> ids,texts;
    for(int split=2;split>=0;--split)for(std::size_t i=0;i<rows.size();++i) {
        auto& row=rows[i];if(row.split!=static_cast<std::size_t>(split))continue;
        const auto id=ids.find(row.id),text=texts.find(row.key);
        if(id!=ids.end()&&rows[id->second].key!=row.key)
            throw std::invalid_argument("Conflicting TSV records with the same ID: "+row.id);
        const bool duplicate=id!=ids.end()||text!=texts.end();
        const bool cross=(id!=ids.end()&&rows[id->second].split!=row.split)||(text!=texts.end()&&rows[text->second].split!=row.split);
        if(duplicate) {
            if(cross&&tsv.duplicates=="error")throw std::invalid_argument("TSV duplicate across official splits; inspect data or explicitly select --tsv-duplicates holdout-first");
            row.keep=false;++docs.stats.duplicates;
            if((id!=ids.end()&&rows[id->second].label!=row.label)||(text!=texts.end()&&rows[text->second].label!=row.label))
                ++result.splits[row.split].label_disagreements;
            if(cross)++result.splits[row.split].cross_duplicates;else ++result.splits[row.split].within_duplicates;
        }
        // Register even a dropped alias: later records sharing that ID must
        // still be checked for conflicts and held-out membership.
        ids.try_emplace(row.id,i);texts.try_emplace(row.key,i);
    }
    for(auto& row:rows) {
        if(!row.keep)continue;
        auto& stats=result.splits[row.split];
        if(!tsv.labels.contains(row.label)){++stats.filtered;continue;}
        ++stats.selected_labels[row.label];++docs.stats.accepted;
        const auto split=row.split==0?DatasetSplit::training:row.split==1?DatasetSplit::validation:DatasetSplit::test;
        auto& target=row.split==0?docs.training:row.split==1?docs.validation:docs.test;
        identity+=std::to_string(row.split)+":"+row.id+":"+content_fingerprint(row.text)+"\n";
        target.push_back({std::move(row.id),std::move(row.text),split,docs.text_bytes});docs.text_bytes+=target.back().text.size();
    }
    if(docs.training.empty()||docs.validation.empty()||docs.test.empty())throw std::invalid_argument("Selected TSV categories leave an empty official split");
    docs.fingerprint=content_fingerprint(identity);return result;
}
void print_tsv_stats(std::ostream& out,const TsvDataset& dataset) {
    static constexpr const char* names[]={"train","validation","test"};
    for(std::size_t i=0;i<3;++i) {
        const auto& s=dataset.splits[i];out<<"TSV "<<names[i]<<" rows="<<s.rows<<" invalid="<<s.invalid<<" filtered="<<s.filtered
            <<" within_duplicates="<<s.within_duplicates<<" cross_duplicates="<<s.cross_duplicates<<" label_disagreements="<<s.label_disagreements<<'\n';
        for(const auto& [label,count]:s.labels)out<<"  category="<<label<<" raw="<<count<<" selected="
            <<(s.selected_labels.contains(label)?s.selected_labels.at(label):0)<<'\n';
    }
    print_article_stats(out,dataset.documents);
}
}
