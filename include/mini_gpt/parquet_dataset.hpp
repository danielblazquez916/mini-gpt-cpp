#ifndef MINI_GPT_PARQUET_DATASET_HPP
#define MINI_GPT_PARQUET_DATASET_HPP
#include "mini_gpt/conversation.hpp"
#include <iosfwd>

namespace mini_gpt {
struct ParquetColumn { std::string name, type; };
struct ParquetInfo {
    std::vector<ParquetColumn> columns;
    std::uint64_t rows = 0, row_groups = 0;
};
struct Article {
    std::string id, text;
    DatasetSplit split = DatasetSplit::unspecified;
    std::uint64_t source_text_begin = 0; // Metadata only; selected UTF-8 corpus coordinates.
};
struct ParquetOptions {
    std::string text_column = "text", id_column;
    std::uint64_t max_text_bytes = 10000000; // UTF-8 bytes. Low-level API: 0 = unlimited. Never truncate an article.
};
struct ArticleDataset {
    std::vector<Article> training, validation, test;
    DatasetReadStats stats;
    std::uint64_t text_bytes = 0, rows_visited = 0, chunks_read = 0;
    bool budget_reached = false;
    std::string fingerprint;
};
bool parquet_available() noexcept;
ParquetInfo inspect_parquet(const std::filesystem::path& path);
// Reads projected columns in streaming chunks, retaining only the selected prefix.
// Explicit validation/test files are supported; the byte budget is global across files.
ArticleDataset load_parquet_dataset(const ConversationDatasetOptions& options, const ParquetOptions& parquet);
// DailyDialog's English column carries the exact prefix boundaries. Spanish is
// a translation of the whole prefix, so only confident adjacent turns are retained.
ConversationDataset load_daily_dialog_parquet(const ConversationDatasetOptions& options);
ConversationDataset load_alia_parquet(const ConversationDatasetOptions& options);
std::vector<std::string> article_text_segments(std::span<const Article> articles);
std::vector<TokenizedConversation> encode_articles(const BPETokenizer& tokenizer, std::span<const Article> articles, std::size_t workers = 1);
void print_article_stats(std::ostream& out, const ArticleDataset& dataset);
}
#endif
