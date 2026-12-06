#include "mini_gpt/validation.hpp"
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace mini_gpt {
namespace {
void require(bool good, const char* reason) { if (!good) throw std::invalid_argument(reason); }
std::size_t pick(std::size_t size, const std::string& key) {
    return static_cast<std::size_t>(std::stoull(content_fingerprint(key), nullptr, 16) % size);
}
std::string window_fingerprint(const TextDataLoader& loader, std::size_t index) {
    const auto batch = loader.validation_batch(std::span<const std::size_t>(&index, 1));
    std::string bytes;
    for (std::size_t i = 0; i < batch.inputs.size(); ++i) {
        for (auto id : {batch.inputs[i], batch.targets[i]})
            for (int b = 0; b < 4; ++b) bytes += static_cast<char>((id >> (8*b)) & 255);
        bytes += static_cast<char>(batch.mask[i]);
    }
    return content_fingerprint(bytes);
}
std::size_t effective_count(const TextDataLoader& loader, const ValidationOptions& options) {
    auto count = std::min(options.samples, loader.validation_sample_count());
    if (options.mode == "sequential" && count % loader.batch_size())
        count += std::min(loader.batch_size() - count % loader.batch_size(), loader.validation_sample_count() - count);
    return count;
}
std::vector<std::size_t> select(const TextDataLoader& loader, const ValidationCatalog& catalog,
    const ValidationOptions& options) {
    const auto count = effective_count(loader, options);
    if (options.mode == "sequential") {
        auto order = loader.validation_order();
        return {order.begin(), order.begin() + count};
    }
    std::vector<std::vector<std::size_t>> by_document(catalog.documents.size());
    for (std::size_t i = 0; i < catalog.window_documents.size(); ++i) by_document[catalog.window_documents[i]].push_back(i);
    std::vector<std::size_t> documents;
    std::map<std::size_t, std::vector<std::size_t>> region_documents;
    for (std::size_t d = 0; d < by_document.size(); ++d) if (!by_document[d].empty()) {
        documents.push_back(d);
        region_documents[catalog.window_regions[by_document[d].front()]].push_back(d);
    }
    const std::string seed = "article-stratified-v1:" + std::to_string(options.seed) + ":" + catalog.identity;
    const auto unique_count = std::min(count, documents.size());
    std::vector<std::size_t> chosen_docs;
    std::map<std::size_t, std::size_t> region_counts;
    for (std::size_t i = 0; i < unique_count; ++i) {
        const auto begin = i * documents.size() / unique_count, end = (i+1) * documents.size() / unique_count;
        const auto doc = documents[begin + pick(end-begin, seed + ":doc:" + std::to_string(i))];
        chosen_docs.push_back(doc); ++region_counts[catalog.window_regions[by_document[doc].front()]];
    }
    // Guarantee every available source region when the requested sample can cover them.
    if (unique_count >= region_documents.size()) for (const auto& [region, docs] : region_documents) {
        if (region_counts[region]) continue;
        const auto replacement = docs[pick(docs.size(), seed + ":region:" + std::to_string(region))];
        for (auto& doc : chosen_docs) {
            auto old_region = catalog.window_regions[by_document[doc].front()];
            if (region_counts[old_region] > 1) { --region_counts[old_region]; ++region_counts[region]; doc = replacement; break; }
        }
    }
    std::vector<std::size_t> selected;
    std::vector<bool> used(loader.validation_sample_count(), false);
    for (auto doc : chosen_docs) {
        const auto& windows = by_document[doc];
        const auto index = windows[pick(windows.size(), seed + ":window:" + catalog.documents[doc].content_hash)];
        selected.push_back(index); used[index] = true;
    }
    if (selected.size() < count) {
        std::vector<std::pair<std::string, std::size_t>> remaining;
        for (std::size_t i = 0; i < used.size(); ++i) if (!used[i])
            remaining.emplace_back(content_fingerprint(seed + ":extra:" + std::to_string(i)), i);
        std::sort(remaining.begin(), remaining.end());
        for (const auto& [hash, index] : remaining) { if (selected.size() == count) break; selected.push_back(index); }
    }
    return selected;
}
void coverage(ValidationManifest& manifest, const ValidationCatalog& catalog) {
    std::set<std::size_t> docs, regions;
    for (auto w : manifest.windows) { docs.insert(catalog.window_documents.at(w)); regions.insert(catalog.window_regions.at(w)); }
    manifest.articles = docs.size(); manifest.represented_regions = regions.size();
}
}
ValidationDocuments validation_documents(const ArticleDataset& dataset) {
    ValidationDocuments result; result.source_bytes = dataset.text_bytes; result.region_space = "selected-text/article-start";
    for (const auto& a : dataset.training) { result.training_ids.push_back(a.id); result.training_hashes.push_back(content_fingerprint(a.text)); }
    for (const auto& a : dataset.validation) result.heldout.push_back({a.id, content_fingerprint(a.text), a.source_text_begin});
    return result;
}
ValidationDocuments validation_documents(const ConversationDataset& dataset) {
    ValidationDocuments result;
    for (const auto& c : dataset.training) { if (!c.id.empty()) result.training_ids.push_back(c.id); result.training_hashes.push_back(conversation_fingerprint(c)); if(!c.group_id.empty())result.training_groups.push_back(c.group_id); }
    for (const auto& c : dataset.validation) { const auto hash = conversation_fingerprint(c); result.heldout.push_back({c.id.empty() ? "conversation:"+hash : c.id, hash, 0,c.group_id}); }
    return result;
}
ValidationDocuments validation_documents(const CorpusSplit& split) {
    ValidationDocuments result;
    // TXT preserves the existing split of disjoint source positions, without inventing articles.
    result.heldout.push_back({"txt-validation-span", content_fingerprint(split.validation), 0});
    return result;
}
ValidationCatalog make_validation_catalog(const TextDataLoader& loader, ValidationDocuments documents,
    const std::string& dataset, const std::string& tokenizer, const std::string& template_id) {
    require(documents.heldout.size() == loader.validation_document_count(), "Validation document catalogue size mismatch");
    std::unordered_set<std::string> training_ids(documents.training_ids.begin(), documents.training_ids.end());
    std::unordered_set<std::string> training_hashes(documents.training_hashes.begin(), documents.training_hashes.end());
    std::unordered_set<std::string> training_groups(documents.training_groups.begin(),documents.training_groups.end());
    std::set<std::string> heldout_ids;
    ValidationCatalog catalog; catalog.documents = std::move(documents.heldout); catalog.region_space = documents.region_space;
    std::ostringstream identity; identity << "validation-catalog-v1 " << std::quoted(dataset) << ' ' << std::quoted(tokenizer) << ' ' << std::quoted(template_id) << ' ' << loader.seq_len() << ' ' << loader.validation_sample_count() << ' ' << std::quoted(catalog.region_space) << ' ' << documents.source_bytes << '\n';
    for (const auto& d : catalog.documents) {
        require(!training_ids.contains(d.id) && !training_hashes.contains(d.content_hash), "Validation article belongs to training data");
        require(d.group_id.empty() || !training_groups.contains(d.group_id),"Validation tree belongs to training data");
        require(heldout_ids.insert(d.id).second, "Duplicate validation article ID");
        identity << std::quoted(d.id) << ' ' << std::quoted(d.content_hash) << ' ' << d.source_begin << '\n';
        if(!d.group_id.empty())identity<<"group "<<std::quoted(d.group_id)<<'\n';
    }
    std::set<std::size_t> available;
    for (std::size_t i = 0; i < loader.validation_sample_count(); ++i) {
        const auto w = loader.validation_window(i); require(w.document < catalog.documents.size(), "Validation window outside document catalogue");
        auto region = documents.source_bytes ? std::min<std::uint64_t>(9, catalog.documents[w.document].source_begin * 10 / documents.source_bytes) : i * 10 / loader.validation_sample_count();
        catalog.window_documents.push_back(w.document); catalog.window_regions.push_back(static_cast<std::size_t>(region)); available.insert(static_cast<std::size_t>(region));
        identity << w.document << ':' << w.input_start << ':' << w.first_target << ':' << w.length << ':' << region << '\n';
    }
    catalog.available_regions = available.size(); catalog.identity = content_fingerprint(identity.str());
    return catalog;
}
ValidationManifest prepare_validation(const TextDataLoader& loader, const ValidationCatalog& catalog,
    const ValidationOptions& options, const std::filesystem::path& path) {
    require(options.mode == "distributed" || options.mode == "sequential", "Validation mode must be distributed or sequential");
    require(options.samples > 0 && loader.validation_sample_count() > 0, "No validation windows available");
    require(!path.empty(), "Validation manifest path is empty");
    ValidationManifest manifest; manifest.options = options; manifest.catalog_identity = catalog.identity;
    const auto count = effective_count(loader, options);
    if (std::filesystem::exists(path)) {
        std::ifstream in(path, std::ios::binary); std::string magic, identity, mode; unsigned version; std::uint64_t seed; std::size_t samples, windows, seq_len, batch;
        in >> magic >> version >> std::quoted(identity) >> std::quoted(mode) >> seed >> samples >> windows >> seq_len >> batch;
        require(bool(in) && magic == "MINIGPT_VALIDATION" && version == 1, "Invalid validation manifest header");
        require(identity == catalog.identity && mode == options.mode && seed == options.seed && samples == options.samples && windows == count && seq_len == loader.seq_len() && (mode != "sequential" || batch == loader.batch_size()), "Validation manifest configuration/dataset mismatch; choose a new manifest for a different evaluation");
        std::set<std::size_t> seen;
        for (std::size_t i = 0; i < windows; ++i) {
            std::size_t index, start, target, length, region; std::string id, hash, fingerprint;
            in >> index >> start >> target >> length >> region >> std::quoted(id) >> std::quoted(hash) >> std::quoted(fingerprint);
            require(bool(in) && index < loader.validation_sample_count() && seen.insert(index).second, "Invalid/duplicate held-out window in manifest");
            const auto w = loader.validation_window(index); const auto& doc = catalog.documents[w.document];
            require(w.input_start == start && w.first_target == target && w.length == length && region == catalog.window_regions[index] && doc.id == id && doc.content_hash == hash && window_fingerprint(loader, index) == fingerprint, "Validation manifest window identity/content mismatch");
            manifest.windows.push_back(index);
        }
        in >> std::ws; require(in.eof(), "Unexpected trailing validation manifest data"); manifest.loaded = true;
    } else {
        manifest.windows = select(loader, catalog, options);
        require(manifest.windows.size() == count, "Incomplete validation sample");
        std::ofstream out(path, std::ios::binary);
        if (!out) throw std::runtime_error("Cannot create validation manifest: " + path.string());
        out << "MINIGPT_VALIDATION 1\n" << std::quoted(catalog.identity) << ' ' << std::quoted(options.mode) << ' ' << options.seed << ' ' << options.samples << ' ' << count << ' ' << loader.seq_len() << ' ' << loader.batch_size() << '\n';
        for (auto index : manifest.windows) {
            const auto w = loader.validation_window(index); const auto& doc = catalog.documents[w.document];
            out << index << ' ' << w.input_start << ' ' << w.first_target << ' ' << w.length << ' ' << catalog.window_regions[index] << ' ' << std::quoted(doc.id) << ' ' << std::quoted(doc.content_hash) << ' ' << std::quoted(window_fingerprint(loader, index)) << '\n';
        }
        out.close(); if (!out) throw std::runtime_error("Failed to save validation manifest");
    }
    manifest.fingerprint = file_fingerprint(path); coverage(manifest, catalog); return manifest;
}
}
