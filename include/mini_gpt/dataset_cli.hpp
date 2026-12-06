#ifndef MINI_GPT_DATASET_CLI_HPP
#define MINI_GPT_DATASET_CLI_HPP
#include "mini_gpt/cli.hpp"
#include "mini_gpt/conversation_dataset.hpp"
#include "mini_gpt/parquet_dataset.hpp"
#include "mini_gpt/tsv_dataset.hpp"
#include <iosfwd>

namespace mini_gpt {
struct DatasetInput {
    ConversationDatasetOptions options;
    std::string format = "auto";
    bool conversational = false;
    bool assistant_only = false;
    bool parquet = false;
    ParquetOptions articles;
    bool tsv = false;
    TsvOptions comments;
};
void validate_dataset_arguments(const cli::Arguments& args,
    std::initializer_list<std::string_view> flags, std::initializer_list<std::string_view> options);
DatasetInput dataset_input(const cli::Arguments& args, const std::filesystem::path& corpus);
std::map<std::string, std::string> dataset_configuration(const DatasetInput& input);
void restore_configuration_arguments(cli::Arguments& args, const std::map<std::string, std::string>& configuration);
void print_dataset_help(std::ostream& out);
void print_dataset_stats(std::ostream& out, const ConversationDataset& dataset);
}
#endif
