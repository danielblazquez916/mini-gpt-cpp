#ifndef MINI_GPT_TSV_DATASET_HPP
#define MINI_GPT_TSV_DATASET_HPP
#include "mini_gpt/parquet_dataset.hpp"
#include <array>
#include <set>

namespace mini_gpt {
struct TsvOptions {
    std::string text_column = "comment", id_column = "comment_id", label_column = "label";
    std::set<std::string> labels = {"NOE", "OFP"};
    // Across official splits: fail, or retain test > validation > training.
    std::string duplicates = "error";
};
struct TsvSplitStats {
    std::size_t rows = 0, invalid = 0, filtered = 0, within_duplicates = 0, cross_duplicates = 0;
    std::size_t label_disagreements = 0;
    std::map<std::string, std::size_t> labels, selected_labels;
};
struct TsvDataset {
    ArticleDataset documents;
    std::array<TsvSplitStats, 3> splits; // training, validation, test
};
// Strict quoted TSV (doubled quotes, embedded tabs/newlines), streamed by logical record.
// All three official files are required. Deduplicate before filtering categories.
TsvDataset load_tsv_dataset(const ConversationDatasetOptions& options, const TsvOptions& tsv);
void print_tsv_stats(std::ostream& out, const TsvDataset& dataset);
}
#endif
