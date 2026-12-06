#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/conversation.hpp"
#include <array>
#include <algorithm>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <cmath>
#include <set>

namespace mini_gpt {
namespace {
constexpr std::array<std::string_view, 24> dataset_options = {"--format", "--validation-corpus", "--test-corpus",
    "--validation-ratio", "--test-ratio", "--split-seed", "--messages-key", "--role-key", "--content-key",
    "--id-key", "--split-key", "--records-key", "--user-role", "--assistant-role", "--system-role", "--max-records",
    "--text-column", "--id-column", "--max-text-mb", "--dataset-schema", "--language", "--label-column", "--tsv-labels", "--tsv-duplicates"};
constexpr std::array<std::string_view, 2> dataset_flags = {"--skip-invalid", "--assistant-only"};
std::string normalized(const std::filesystem::path& path) {
    return path.empty() ? "" : std::filesystem::absolute(path).lexically_normal().string();
}
std::string number(double value) {
    std::ostringstream out; out << std::setprecision(std::numeric_limits<double>::max_digits10) << value; return out.str();
}
double ratio(const cli::Arguments& args, std::string_view key, const std::string& fallback) {
    const auto text = cli::value(args, key, fallback);
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value)) throw std::invalid_argument("Invalid split ratio");
    return value;
}
}
void validate_dataset_arguments(const cli::Arguments& args, std::initializer_list<std::string_view> flags,
    std::initializer_list<std::string_view> options) {
    cli::Arguments filtered{args.front()};
    for (std::size_t i = 1; i < args.size(); ++i) {
        if (std::find(dataset_flags.begin(), dataset_flags.end(), args[i]) != dataset_flags.end()) continue;
        if (std::find(dataset_options.begin(), dataset_options.end(), args[i]) != dataset_options.end() || args[i] == "--max-record-bytes") {
            static_cast<void>(cli::value(args, args[i], ""));
            ++i;
        } else filtered.push_back(args[i]);
    }
    cli::validate(filtered, flags, options);
}
DatasetInput dataset_input(const cli::Arguments& args, const std::filesystem::path& corpus) {
    DatasetInput result;
    auto& options = result.options;
    options.corpus = normalized(corpus);
    options.validation_corpus = normalized(cli::value(args, "--validation-corpus", ""));
    options.test_corpus = normalized(cli::value(args, "--test-corpus", ""));
    result.format = cli::value(args, "--format", "auto");
    if (result.format != "auto" && result.format != "txt" && result.format != "json" && result.format != "jsonl" && result.format != "parquet" && result.format != "tsv")
        throw std::invalid_argument("--format must be auto, txt, json, jsonl, parquet or tsv");
    options.reader.dataset_schema = cli::value(args, "--dataset-schema", "flat");
    const bool daily_dialog = options.reader.dataset_schema == "dailydialog-es";
    const bool alia = options.reader.dataset_schema == "alia-sft";
    const bool parquet_source = result.format == "parquet" || (result.format == "auto" &&
        (corpus.extension() == ".parquet" || (alia && std::filesystem::is_directory(corpus))));
    if ((daily_dialog || alia) && !parquet_source)
        throw std::invalid_argument("DailyDialog and ALIA require Parquet input");
    result.parquet = parquet_source && !daily_dialog && !alia;
    result.tsv = result.format == "tsv" || (result.format == "auto" && corpus.extension() == ".tsv");
    result.conversational = daily_dialog || alia || result.format == "json" || result.format == "jsonl" ||
        (result.format == "auto" && (std::filesystem::is_directory(corpus) || corpus.extension() == ".json" ||
            corpus.extension() == ".jsonl" || corpus.extension() == ".ndjson"));
    if (result.conversational) options.reader.format = result.format;
    else cli::require_input_file(corpus);
    options.reader.language=cli::value(args,"--language",alia ? "es" : "");
    if(options.reader.dataset_schema!="flat" && options.reader.dataset_schema!="oasst2" && !daily_dialog && !alia)
        throw std::invalid_argument("--dataset-schema must be flat, oasst2, dailydialog-es or alia-sft");
    if(options.reader.dataset_schema=="oasst2" && (!result.conversational || options.reader.language.empty()))
        throw std::invalid_argument("OASST2 requires JSON/JSONL and --language");
    if(options.reader.dataset_schema!="oasst2" && !alia && !options.reader.language.empty())
        throw std::invalid_argument("--language requires --dataset-schema oasst2 or alia-sft");
    options.validation_ratio = ratio(args, "--validation-ratio", alia ? "0.05" : "0.1");
    options.test_ratio = ratio(args, "--test-ratio", alia ? "0.05" : "0");
    const auto split_seed = cli::size_value(args, "--split-seed", 42, 0);
    if (split_seed > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("split-seed exceeds uint32");
    options.split_seed = static_cast<std::uint32_t>(split_seed);
    options.reader.skip_invalid = cli::has(args, "--skip-invalid");
    options.reader.max_records = cli::size_value(args, "--max-records", 0, 0);
    options.reader.max_record_bytes = cli::size_value(args, "--max-record-bytes", 16 * 1024 * 1024);
    auto& schema = options.reader.schema;
    schema.messages_key = cli::value(args, "--messages-key", "messages");
    schema.role_key = cli::value(args, "--role-key", "role");
    schema.content_key = cli::value(args, "--content-key", "content");
    schema.id_key = cli::value(args, "--id-key", "id");
    schema.split_key = cli::value(args, "--split-key", "metadata.split");
    schema.records_key = cli::value(args, "--records-key", "");
    const auto add_role = [&](std::string_view option, const std::string& fallback, MessageRole role) {
        const auto value = cli::value(args, option, fallback);
        const auto [it, inserted] = schema.roles.emplace(value, role);
        if (value.empty() || (!inserted && it->second != role)) throw std::invalid_argument("Conflicting/empty role alias");
    };
    add_role("--user-role", "user", MessageRole::user);
    add_role("--assistant-role", "assistant", MessageRole::assistant);
    add_role("--system-role", "system", MessageRole::system);
    result.assistant_only = cli::has(args, "--assistant-only");
    if (alia) {
        if (!parquet_available()) throw std::invalid_argument("Parquet support disabled; configure MINI_GPT_ENABLE_PARQUET=ON");
        if (options.reader.language != "es" || !std::filesystem::is_directory(corpus) ||
            !options.validation_corpus.empty() || !options.test_corpus.empty())
            throw std::invalid_argument("ALIA requires a directory of Parquet shards, lang es and derived splits");
        if (cli::has(args, "--max-text-mb") || cli::has(args, "--text-column") || cli::has(args, "--id-column"))
            throw std::invalid_argument("ALIA uses fixed native columns and --max-records for debug subsets");
    } else if (daily_dialog) {
        if (!parquet_available()) throw std::invalid_argument("Parquet support disabled; configure MINI_GPT_ENABLE_PARQUET=ON");
        cli::require_input_file(corpus);
        if (options.validation_corpus.empty() || options.test_corpus.empty())
            throw std::invalid_argument("DailyDialog requires --validation-corpus and --test-corpus");
        cli::require_input_file(options.validation_corpus);
        cli::require_input_file(options.test_corpus);
        if ((cli::has(args, "--validation-ratio") && options.validation_ratio != 0) || options.test_ratio != 0)
            throw std::invalid_argument("DailyDialog uses official splits; split ratios must be zero or omitted");
        if (cli::has(args, "--max-text-mb") || cli::has(args, "--text-column") || cli::has(args, "--id-column"))
            throw std::invalid_argument("DailyDialog uses fixed dialog/dialog_es columns and conversation limits (--max-records)");
        options.validation_ratio = 0;
    } else if (result.tsv) {
        if(result.assistant_only)throw std::invalid_argument("--assistant-only requires conversations; TSV comments are independent documents");
        if(options.validation_corpus.empty()||options.test_corpus.empty())throw std::invalid_argument("TSV requires --validation-corpus and --test-corpus (official splits)");
        if((cli::has(args,"--validation-ratio")&&options.validation_ratio!=0)||(cli::has(args,"--test-ratio")&&options.test_ratio!=0))
            throw std::invalid_argument("TSV uses official splits; split ratios must be zero or omitted");
        options.validation_ratio=0;options.test_ratio=0;
        result.comments.text_column=cli::value(args,"--text-column","comment");
        result.comments.id_column=cli::value(args,"--id-column","comment_id");
        result.comments.label_column=cli::value(args,"--label-column","label");
        result.comments.duplicates=cli::value(args,"--tsv-duplicates","error");
        if(result.comments.duplicates!="error"&&result.comments.duplicates!="holdout-first")throw std::invalid_argument("--tsv-duplicates must be error or holdout-first");
        const auto labels=cli::value(args,"--tsv-labels","NOE,OFP");result.comments.labels.clear();
        std::size_t start=0;
        do {
            auto end=labels.find(',',start);auto label=labels.substr(start,end==std::string::npos?end:end-start);
            if(label.empty()||label.find_first_of(" \t\r\n")!=std::string::npos||!result.comments.labels.insert(label).second)
                throw std::invalid_argument("--tsv-labels requires distinct comma-separated labels");
            if(end==std::string::npos)break;
            start=end+1;
        }while(true);
        if(cli::has(args,"--max-text-mb"))throw std::invalid_argument("--max-text-mb requires Parquet");
    } else if (result.parquet) {
        if (!parquet_available()) throw std::invalid_argument("Parquet support disabled; configure MINI_GPT_ENABLE_PARQUET=ON");
        if (result.assistant_only) throw std::invalid_argument("--assistant-only requires conversational JSON/JSONL, not article Parquet");
        result.articles.text_column = cli::value(args, "--text-column", "text");
        result.articles.id_column = cli::value(args, "--id-column", "");
        const auto mb = cli::size_value(args, "--max-text-mb", 10, 1);
        if (mb > std::numeric_limits<std::uint64_t>::max() / 1000000)
            throw std::invalid_argument("--max-text-mb exceeds uint64 byte capacity");
        result.articles.max_text_bytes = mb * std::uint64_t{1000000};
    } else if (cli::has(args, "--text-column") || cli::has(args, "--id-column") || cli::has(args, "--max-text-mb"))
        throw std::invalid_argument("--text-column, --id-column and --max-text-mb require Parquet articles");
    if(!result.tsv&&(cli::has(args,"--label-column")||cli::has(args,"--tsv-labels")||cli::has(args,"--tsv-duplicates")))
        throw std::invalid_argument("TSV category options require --format tsv");
    if (!result.conversational && !result.parquet && !result.tsv && (result.assistant_only || !options.validation_corpus.empty() ||
        !options.test_corpus.empty() || options.test_ratio != 0 || options.reader.max_records != 0))
        throw std::invalid_argument("Conversation-only options require JSON/JSONL input");
    if (options.validation_ratio < 0 || options.test_ratio < 0 || options.validation_ratio + options.test_ratio >= 1)
        throw std::invalid_argument("Invalid split ratios");
    return result;
}
std::map<std::string, std::string> dataset_configuration(const DatasetInput& input) {
    const auto& options = input.options;
    const auto& schema = options.reader.schema;
    std::map<std::string, std::string> result{
        {"--corpus", normalized(options.corpus)}, {"--format", input.format},
        {"--validation-corpus", normalized(options.validation_corpus)}, {"--test-corpus", normalized(options.test_corpus)},
        {"--validation-ratio", number(options.validation_ratio)}, {"--test-ratio", number(options.test_ratio)},
        {"--split-seed", std::to_string(options.split_seed)}, {"--messages-key", schema.messages_key},
        {"--role-key", schema.role_key}, {"--content-key", schema.content_key}, {"--id-key", schema.id_key},
        {"--split-key", schema.split_key}, {"--records-key", schema.records_key},
        {"--max-records", std::to_string(options.reader.max_records)},
        {"--max-record-bytes", std::to_string(options.reader.max_record_bytes)},
        {"--skip-invalid", options.reader.skip_invalid ? "1" : "0"},
        {"--assistant-only", input.assistant_only ? "1" : "0"},
        {"template", input.conversational ? conversation_template : "txt-v1"}};
    // Store only configured non-standard aliases; the standard roles are always accepted.
    for (const auto& [name, role] : schema.roles) {
        const std::string key = role == MessageRole::user ? "--user-role" :
            role == MessageRole::assistant ? "--assistant-role" : "--system-role";
        const std::string standard = role == MessageRole::user ? "user" : role == MessageRole::assistant ? "assistant" : "system";
        if (name != standard) result[key] = name;
    }
    if (input.parquet) {
        result["--text-column"] = input.articles.text_column;
        result["--id-column"] = input.articles.id_column;
        result["--max-text-mb"] = std::to_string(input.articles.max_text_bytes / 1000000);
        result["template"] = "mini-gpt-article-v1";
    }
    if(input.tsv) {
        result["--text-column"]=input.comments.text_column;result["--id-column"]=input.comments.id_column;
        result["--label-column"]=input.comments.label_column;result["--tsv-duplicates"]=input.comments.duplicates;
        std::string labels;for(const auto& label:input.comments.labels){if(!labels.empty())labels+=',';labels+=label;}
        result["--tsv-labels"]=labels;result["tsv_policy"]="quoted-official-canonical-whitespace-v1";
        result["template"]="mini-gpt-article-v1";
    }
    if (options.reader.dataset_schema == "dailydialog-es") {
        result["--dataset-schema"] = options.reader.dataset_schema;
        result["prefix_policy"] = "daily-dialog-es-adjacent-prefix-v1";
    } else if (options.reader.dataset_schema == "alia-sft") {
        result["--dataset-schema"] = options.reader.dataset_schema;
        result["--language"] = options.reader.language;
        result["alia_selection"] = "alia-sft-es-grouped-v1";
    } else if(options.reader.dataset_schema!="flat") {
        result["--dataset-schema"]=options.reader.dataset_schema;
        result["--language"]=options.reader.language;
        result["tree_policy"]="oasst2-maximal-monolingual-v1";
    }
    return result;
}
void restore_configuration_arguments(cli::Arguments& args, const std::map<std::string, std::string>& configuration) {
    for (const auto& [key, value] : configuration) {
        if (!key.starts_with("--") || cli::has(args, key)) continue;
        if (key == "--skip-invalid" || key == "--assistant-only") {
            if (value == "1") args.push_back(key);
        } else { args.push_back(key); args.push_back(value); }
    }
}
void print_dataset_help(std::ostream& out) {
    out << "\nDatasets: --format auto|txt|json|jsonl|parquet|tsv; directories support JSON split shards.\n"
        << "  TSV comments: --text-column comment --id-column comment_id --label-column label\n"
        << "  --tsv-labels NOE,OFP  Category whitelist; official training/dev/test files required\n"
        << "  --tsv-duplicates error|holdout-first  Default error; explicit test > dev > train deduplication\n"
        << "  Parquet articles: --text-column <name> (text) --id-column <name> (optional VARCHAR)\n"
        << "  --max-text-mb <N>  Parquet UTF-8 text budget, positive integer MB=1000000 bytes; default 10\n"
        << "                    Deterministic prefix; stop before overflowing a complete article\n"
        << "  --validation-corpus <file> --test-corpus <file>  Official split files\n"
        << "  --validation-ratio <x> --test-ratio <x> --split-seed <N>  Unlabelled conversations only\n"
        << "  --messages-key <path> --role-key <path> --content-key <path> --id-key <path>\n"
        << "  --split-key <path> (default metadata.split; empty disables) --records-key <root-array-key>\n"
        << "  --user-role <alias> --assistant-role <alias> --system-role <alias>\n"
        << "  --skip-invalid  Reject/report bad records without using partial conversations\n"
        << "  --max-records <N>  First N records per file; 0 = all (debug subsets)\n"
        << "  --max-record-bytes <N>  Default 16777216; JSON depth limit 64\n"
        << "  --assistant-only  Supervise assistant responses/endings (gpt_train)\n";
    out << "  --dataset-schema flat|oasst2|dailydialog-es|alia-sft\n"
        << "  DailyDialog: Parquet dialog/dialog_es; three official files; --max-records limits chains per file\n"
        << "  ALIA: directory of train-*.parquet; lang=es; grouped splits default 90/5/5\n"
        << "  --language <lang>  Required for OASST2; prune mixed-language branches\n";
}
void print_dataset_stats(std::ostream& out, const ConversationDataset& dataset) {
    out << "Conversations train=" << dataset.training.size() << " validation=" << dataset.validation.size()
        << " test=" << dataset.test.size() << " rejected=" << dataset.stats.rejected
        << " duplicates=" << dataset.stats.duplicates << '\n';
    for (const auto& diagnostic : dataset.stats.diagnostics) out << "  skipped: " << diagnostic << '\n';
    const auto& alia = dataset.alia;
    if (alia.shards) {
        out << "ALIA shards=" << alia.shards << " rows=" << alia.source_rows << " spanish=" << alia.spanish_rows
            << " labelled_math=" << alia.labelled_math << " other_tasks=" << alia.other_tasks
            << " matching_rows=" << alia.matching_rows << " residual_math=" << alia.residual_math
            << " duplicate_prompts=" << alia.prompt_duplicates << " groups=" << alia.groups << '\n';
        out << "ALIA user_turns=" << alia.user_turns << " unique_questions=" << alia.unique_questions
            << " assistant_turns=" << alia.assistant_turns << " unique_answers=" << alia.unique_answers
            << " multi_turn=" << alia.multi_turn << " fingerprint=" << dataset.fingerprint << '\n';
        for (const auto& [task, count] : alia.tasks) out << "ALIA task=" << task << " conversations=" << count << '\n';
        for (const auto& [topic, count] : alia.topics) out << "ALIA keyword_topic=" << topic << " conversations=" << count << '\n';
    }
    constexpr std::array split_names{"train", "validation", "test"};
    for (std::size_t i = 0; i < split_names.size(); ++i) {
        const auto& split = dataset.daily_dialog[i];
        if (!split.rows) continue;
        out << "DailyDialog split=" << split_names[i] << " rows=" << split.rows << " chains=" << split.chains
            << " redundant_prefix_rows=" << split.rows - split.chains << " odd_endings=" << split.odd_endings
            << " missing_translations=" << split.missing_translations << " truncated_chains=" << split.truncated_chains
            << " unusable_chains=" << split.unusable_chains << " duplicates_within=" << split.duplicates_within
            << " duplicates_across=" << split.duplicates_across << " turns_kept=" << split.turns_kept << '\n';
    }
    if(dataset.stats.trees) {
        out<<"Trees read="<<dataset.stats.trees<<" usable="<<dataset.stats.usable_trees<<" nodes="<<dataset.stats.nodes
           <<" language_pruned_branches="<<dataset.stats.language_pruned<<" quality_pruned_branches="<<dataset.stats.quality_pruned<<'\n';
        for(const auto& [lang,nodes]:dataset.stats.languages)out<<"  Language "<<lang<<" nodes="<<nodes<<'\n';
        for(const auto& [name,records]:std::initializer_list<std::pair<const char*,const std::vector<Conversation>*>>{{"train",&dataset.training},{"validation",&dataset.validation},{"test",&dataset.test}}) {
            std::set<std::string> trees,messages;std::size_t turns=0,users=0,assistants=0;
            for(const auto& c:*records) {trees.insert(c.group_id);turns+=c.messages.size();messages.insert(c.message_ids.begin(),c.message_ids.end());for(const auto& m:c.messages)(m.role==MessageRole::assistant?assistants:users)++;}
            out<<"  Split "<<name<<" trees="<<trees.size()<<" conversations="<<records->size()<<" turns="<<turns<<" user_turns="<<users<<" assistant_turns="<<assistants<<" unique_messages="<<messages.size()<<'\n';
        }
    }
}
}
