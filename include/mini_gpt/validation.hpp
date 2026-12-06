#ifndef MINI_GPT_VALIDATION_HPP
#define MINI_GPT_VALIDATION_HPP
#include "mini_gpt/data_loader.hpp"
#include "mini_gpt/parquet_dataset.hpp"

namespace mini_gpt {
struct ValidationDocument {
    std::string id, content_hash;
    std::uint64_t source_begin = 0;
    std::string group_id;
};
struct ValidationDocuments {
    std::vector<ValidationDocument> heldout;
    std::vector<std::string> training_ids, training_hashes;
    std::uint64_t source_bytes = 0;
    std::string region_space = "validation-windows";
    std::vector<std::string> training_groups;
};
ValidationDocuments validation_documents(const ArticleDataset& dataset);
ValidationDocuments validation_documents(const ConversationDataset& dataset);
ValidationDocuments validation_documents(const CorpusSplit& split);

struct ValidationCatalog {
    std::string identity, region_space;
    std::vector<ValidationDocument> documents;
    std::vector<std::size_t> window_documents, window_regions;
    std::size_t regions = 10, available_regions = 0;
};
ValidationCatalog make_validation_catalog(const TextDataLoader& loader, ValidationDocuments documents,
    const std::string& dataset_fingerprint, const std::string& tokenizer_fingerprint, const std::string& template_id);

struct ValidationOptions {
    std::string mode = "distributed"; // sequential preserves historical prefix/rounding.
    std::size_t samples = 16;
    std::uint64_t seed = 42;
};
struct ValidationManifest {
    ValidationOptions options;
    std::string catalog_identity, fingerprint;
    std::vector<std::size_t> windows;
    std::size_t articles = 0, represented_regions = 0;
    bool loaded = false;
};
ValidationManifest prepare_validation(const TextDataLoader& loader, const ValidationCatalog& catalog,
    const ValidationOptions& options, const std::filesystem::path& manifest_path);
}
#endif
