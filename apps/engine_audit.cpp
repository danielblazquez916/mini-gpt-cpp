#include "mini_gpt/adamw.hpp"
#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/training_batch.hpp"
#include "mini_gpt/training_state.hpp"
#include "mini_gpt/training_step.hpp"
#include "mini_gpt/validation.hpp"
#include "mini_gpt/cuda/engine.cuh"
#include "mini_gpt/cuda/memory.cuh"
#include "mini_gpt/cuda/registry.cuh"
#include "audit_reference.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <set>

namespace {
using namespace mini_gpt;
using Clock = std::chrono::steady_clock;
double secs(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}
long long timestamp() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}
void check(bool ok, const char* error) { if (!ok) throw std::runtime_error(error); }

constexpr std::array<const char*, 5> topics = {"municipality_demography", "other_geography",
    "taxonomy", "audiovisual", "other_or_unclassified"};
std::size_t topic(std::string_view body) {
    std::string text(body);
    for (char& c : text) if (c >= 'A' && c <= 'Z') c += 'a' - 'A';
    const auto has = [&](std::string_view phrase) { return text.find(phrase) != std::string::npos; };
    if ((has("municipio") || has("localidad") || has("condado")) &&
        (has("habitantes") || has("censo") || has("demograf") || has("poblaci"))) return 0;
    if (has("municipio") || has("localidad") || has("provincia") || has("geograf")) return 1;
    if (has("especie") && (has("familia") || has("taxonom") || has("género"))) return 2;
    if (has("película") || has("serie de televis") || has("dirigida por")) return 3;
    return 4;
}
std::vector<std::size_t> describe(std::string_view split, const std::vector<Article>& docs,
    const std::vector<TokenizedConversation>& encoded) {
    std::vector<std::size_t> labels;
    std::array<std::size_t, topics.size()> articles{}, tokens{};
    std::size_t census = 0, inhabitants = 0, repeated_prefix = 0;
    std::set<std::string> prefixes;
    for (std::size_t i = 0; i < docs.size(); ++i) {
        const auto& text = docs[i].text;
        const auto label = topic(text);
        labels.push_back(label);
        ++articles[label];
        tokens[label] += encoded[i].ids.size() - 2;
        census += text.find("censo") != std::string::npos;
        inhabitants += text.find("habitantes") != std::string::npos;
        if (text.size() >= 160) {
            auto prefix = text.substr(0, 160);
            for (auto& c : prefix) if (c >= '0' && c <= '9') c = '#';
            repeated_prefix += !prefixes.insert(content_fingerprint(prefix)).second;
        }
    }
    for (std::size_t i = 0; i < topics.size(); ++i)
        std::cout << "TOPIC " << split << ' ' << topics[i] << " articles=" << articles[i] << " body_tokens=" << tokens[i] << '\n';
    std::cout << "PATTERNS " << split << " censo=" << census << " habitantes=" << inhabitants
              << " duplicate_160_byte_prefix_digit_normalized=" << repeated_prefix << '\n' << std::flush;
    return labels;
}
void coverage(const TextDataLoader& loader, const TrainingState& state, std::span<const std::size_t> labels) {
    std::size_t all = 0, all_real = 0, consumed = 0, consumed_real = 0;
    std::size_t same_doc_batches = 0, all_geography_batches = 0;
    std::set<std::size_t> seen, batch;
    bool all_geography = true;
    std::array<std::size_t, topics.size()> used{};
    for (std::size_t i = 0; i < state.data.training_order.size(); ++i) {
        const auto window = loader.training_window_stats(state.data.training_order[i]);
        all += window.supervised;
        all_real += window.real;
        if (i >= state.data.training_cursor) continue;
        consumed += window.supervised;
        consumed_real += window.real;
        seen.insert(window.document);
        batch.insert(window.document);
        all_geography = all_geography && labels[window.document] <= 1;
        used[labels[window.document]] += window.supervised;
        if ((i + 1) % loader.batch_size() == 0) {
            same_doc_batches += batch.size() < loader.batch_size();
            all_geography_batches += all_geography;
            batch.clear();
            all_geography = true;
        }
    }
    std::cout << "COVERAGE windows=" << loader.training_sample_count() << " cursor=" << state.data.training_cursor
              << " epoch=" << state.epoch << " distinct_documents=" << seen.size() << " total_documents=" << labels.size()
              << " consumed_supervised_in_epoch=" << consumed << " consumed_real_in_epoch=" << consumed_real
              << " saved_real_total=" << state.processed_tokens << " epoch_supervised=" << all << " epoch_real=" << all_real
              << " same_doc_batches=" << same_doc_batches << " all_geography_batches=" << all_geography_batches << '\n';
    for (std::size_t i = 0; i < used.size(); ++i)
        std::cout << "CONSUMED_TOPIC " << topics[i] << " supervised=" << used[i] << '\n';
    std::cout << std::flush;
}
void context_probe(GPT& model, const TextDataLoader& loader, const ValidationManifest& manifest) {
    struct Example { std::vector<std::uint32_t> prefix; std::uint32_t target; std::size_t document; };
    std::vector<Example> eligible;
    constexpr std::size_t length = 96;
    for (std::size_t offset = 0; offset < manifest.windows.size(); ++offset) {
        const auto index = manifest.windows[offset];
        const auto batch = loader.validation_batch(std::span(&index, 1));
        const auto window = loader.validation_window(index);
        if (batch.row_lengths[0] < length) continue;
        auto end = length - 1;
        while (end + 1 < batch.row_lengths[0] && !batch.mask[end]) ++end;
        if (!batch.mask[end]) continue;
        eligible.push_back({
            {batch.inputs.begin() + (end + 1 - length), batch.inputs.begin() + end + 1}, batch.targets[end], window.document});
    }
    const auto count = std::min<std::size_t>(48, eligible.size());
    check(count >= 2, "Not enough eligible held-out examples");
    std::vector<Example> examples;
    for (std::size_t i = 0; i < count; ++i)
        examples.push_back(std::move(eligible[(2 * i + 1) * eligible.size() / (2 * count)]));
    std::cout << "CONTEXT_SELECTION eligible=" << eligible.size() << " evenly_spaced=" << count << '\n';
    std::mt19937 generator(42);
    constexpr std::array<const char*, 4> modes = {"correct", "shuffled", "foreign", "short16"};
    std::vector<double> reference;
    for (std::size_t mode = 0; mode < modes.size(); ++mode) {
        double loss = 0, probability = 0;
        std::size_t worse = 0;
        for (std::size_t i = 0; i < examples.size(); ++i) {
            auto prefix = examples[i].prefix;
            if (mode == 1) std::shuffle(prefix.begin(), prefix.end() - 1, generator);
            if (mode == 2) {
                std::size_t foreign = (i + 1) % examples.size();
                while (examples[foreign].document == examples[i].document && foreign != i)
                    foreign = (foreign + 1) % examples.size();
                check(foreign != i, "Missing foreign document");
                std::copy_n(examples[foreign].prefix.begin(), prefix.size() - 1, prefix.begin());
            }
            if (mode == 3) prefix.erase(prefix.begin(), prefix.end() - 16);
            const auto logits = model.forward(prefix, 1, prefix.size());
            const auto tail = logits.data().last(model.vocab_size());
            Tensor row({1, 1, model.vocab_size()}, std::vector<float>(tail.begin(), tail.end()));
            const auto target = examples[i].target;
            const auto nll = audit_reference::cross_entropy(row, std::span(&target, 1)).mean;
            loss += nll;
            probability += std::exp(-nll);
            if (!mode) reference.push_back(nll);
            else worse += nll > reference[i];
        }
        std::cout << "CONTEXT mode=" << modes[mode] << " targets=" << examples.size() << " nll=" << loss / examples.size()
                  << " mean_target_probability=" << probability / examples.size() << " worse_than_correct=" << worse << '\n' << std::flush;
    }
}

void overlap_probe(GPT& model, const std::vector<TokenizedConversation>& docs, std::size_t length, std::size_t batch_size) {
    cuda::set_engine(cuda::Engine::fp32);
    for (auto overlap : {std::size_t{0}, length / 4, length / 2, 3 * length / 4}) {
        TextDataLoader loader(docs, {}, length, batch_size, 42, false, overlap);
        const auto first = *loader.next_batch();
        model.zero_grad();
        model.backward(first.inputs, first.batch_size, first.seq_len, first.targets, first.mask);
        cuda::synchronize();
        loader.reset_epoch();
        std::size_t real = 0, supervised = 0, positions = 0, microsteps = 0;
        const auto start = Clock::now();
        while (auto b = loader.next_batch()) {
            model.zero_grad();
            model.backward(b->inputs, b->batch_size, b->seq_len, b->targets, b->mask);
            positions += b->inputs.size();
            real += b->real_tokens;
            supervised += b->supervised_tokens;
            ++microsteps;
        }
        cuda::synchronize();
        const double seconds = secs(start);
        std::cout << "OVERLAP_TIMED tokens=" << overlap << " documents=" << docs.size() << " microsteps=" << microsteps
                  << " positions=" << positions << " real=" << real << " supervised=" << supervised
                  << " seconds=" << seconds << " supervised_per_second=" << supervised / seconds << '\n' << std::flush;
    }
}
void numeric_probe(GPT& model, const SequenceBatch& batch) {
    cuda::set_engine(cuda::Engine::fp32);
    auto hidden = model.embedding().forward(batch.inputs, batch.batch_size, batch.seq_len);
    const auto activation = [](const Tensor& tensor, const char* phase, std::size_t layer) {
        double sum = 0, maximum = 0;
        for (float value : tensor.data()) {
            sum += double(value) * value;
            maximum = std::max(maximum, std::abs(double(value)));
        }
        std::cout << "ACTIVATION phase=" << phase << " layer=" << layer
                  << " rms=" << std::sqrt(sum / tensor.size()) << " max_abs=" << maximum << '\n';
    };
    activation(hidden, "embedding", 0);
    for (std::size_t i = 0; i < model.blocks().size(); ++i) {
        hidden = model.blocks()[i].forward(hidden);
        activation(hidden, "residual", i + 1);
    }
    activation(model.final_norm().forward(hidden), "final_layernorm", 0);
    for (auto mode : {cuda::Engine::reference, cuda::Engine::fp32, cuda::Engine::tf32, cuda::Engine::fp16}) {
        cuda::set_engine(mode);
        model.zero_grad();
        const double scale = mode == cuda::Engine::fp16 ? 128 : 1;
        const auto loss = model.backward(batch.inputs, batch.batch_size, batch.seq_len, batch.targets, batch.mask, {}, scale);
        const auto params = gpt_parameters(model);
        const auto norm = gradient_global_norm(params) / scale;
        std::cout << "NUMERIC mode=" << static_cast<int>(mode) << " loss=" << loss << " gradient_norm=" << norm << '\n';
        if (mode == cuda::Engine::fp32) {
            for (const auto& p : params) {
                double norm2 = 0;
                for (const auto g : std::as_const(*p.gradient).data()) norm2 += double(g) * g;
                std::cout << "GRADIENT " << p.name << " norm=" << std::sqrt(norm2) << '\n';
            }
        }
        std::cout << std::flush;
    }
    cuda::set_engine(cuda::Engine::fp32);
}

struct Scenario {
    const char* name;
    cuda::Engine engine;
    BatchLayout layout;
    std::size_t accum;
    bool bucket = false;
};
constexpr Scenario cases[] = {
    {"fp32", cuda::Engine::fp32, BatchLayout::padded, 1},
    {"tf32", cuda::Engine::tf32, BatchLayout::padded, 1},
    {"fp16", cuda::Engine::fp16, BatchLayout::padded, 1},
    {"trimmed", cuda::Engine::fp32, BatchLayout::trimmed, 1},
    {"packed", cuda::Engine::fp32, BatchLayout::packed, 1},
    {"bucket", cuda::Engine::fp32, BatchLayout::trimmed, 1, true},
    {"acc4", cuda::Engine::fp32, BatchLayout::padded, 4},
    {"acc8", cuda::Engine::fp32, BatchLayout::padded, 8},
    {"acc16", cuda::Engine::fp32, BatchLayout::padded, 16},
    {"reference", cuda::Engine::reference, BatchLayout::padded, 1}
};
void benchmark(const std::filesystem::path& checkpoint, const std::filesystem::path& optimizer_file,
    const TextDataLoader& loader, std::span<const std::size_t> indices, const Scenario& spec, std::size_t measured) {
    cuda::trim_device_cache(0);
    cuda::set_engine(spec.engine);
    GPT model = GPT::load(checkpoint);
    AdamW optimizer = AdamW::load(optimizer_file, model);
    const double lr = optimizer.config().learning_rate;
    const auto micro = loader.batch_size();
    std::vector<std::size_t> measured_order(indices.begin() + 2 * micro, indices.begin() + (2 + measured) * micro);
    if (spec.bucket) std::stable_sort(measured_order.begin(), measured_order.end(), [&](auto a, auto b) {
        return loader.training_window_stats(a).real < loader.training_window_stats(b).real;
    });
    const auto batches = [&](std::span<const std::size_t> order) {
        std::vector<SequenceBatch> result;
        for (std::size_t i = 0; i < order.size(); i += micro)
            result.push_back(arrange_batch(loader.training_batch(order.subspan(i, micro)), spec.layout));
        return result;
    };
    const auto warm = batches(indices.first(2 * micro));
    const auto workload = batches(measured_order);
    double scale = spec.engine == cuda::Engine::fp16 ? 128 : 1;
    for (const auto& batch : warm) train_update(model, optimizer, std::span(&batch, 1), 1, scale, lr);
    cuda::reset_peak_live_device_bytes();
    cuda::reset_transfer_stats();
    std::cout << "BENCH_BEGIN " << spec.name << " unix_ms=" << timestamp() << '\n' << std::flush;
    UpdateMetrics total;
    double min_step = 1e9, max_step = 0, min_norm = 1e9, max_norm = 0;
    std::size_t steps = 0, clipped = 0;
    for (std::size_t i = 0; i < workload.size(); i += spec.accum) {
        const auto count = std::min(spec.accum, workload.size() - i);
        const auto m = train_update(model, optimizer, std::span(workload).subspan(i, count), 1, scale, lr);
        total.positions += m.positions;
        total.real += m.real;
        total.supervised += m.supervised;
        total.seconds += m.seconds;
        total.microbatch_seconds += m.microbatch_seconds;
        total.optimizer_seconds += m.optimizer_seconds;
        total.loss += m.loss * m.supervised;
        total.overflow_retries += m.overflow_retries;
        min_step = std::min(min_step, m.seconds);
        max_step = std::max(max_step, m.seconds);
        min_norm = std::min(min_norm, m.norm_before);
        max_norm = std::max(max_norm, m.norm_before);
        clipped += m.clipping_factor < 1;
        ++steps;
    }
    const auto transfers = cuda::transfer_stats();
    std::cout << "BENCH " << spec.name << " unix_ms=" << timestamp() << " microsteps=" << measured << " updates=" << steps
              << " seconds=" << total.seconds << " positions=" << total.positions << " real=" << total.real
              << " supervised=" << total.supervised << " padding=" << 1.0 - double(total.real) / total.positions
              << " overlap=" << total.real - total.supervised << " pos_s=" << total.positions / total.seconds
              << " real_s=" << total.real / total.seconds << " sup_s=" << total.supervised / total.seconds
              << " micro_ms=" << 1000 * total.microbatch_seconds / measured << " update_ms=" << 1000 * total.seconds / steps
              << " adam_ms=" << 1000 * total.optimizer_seconds / steps
              << " min_update_ms=" << 1000 * min_step << " max_update_ms=" << 1000 * max_step
              << " loss=" << total.loss / total.supervised << " norm_min=" << min_norm << " norm_max=" << max_norm
              << " clipped=" << clipped << " retries=" << total.overflow_retries
              << " pool_reserved_bytes=" << cuda::cached_device_bytes() << " pool_live_peak_bytes=" << cuda::peak_live_device_bytes()
              << " registry_h2d=" << transfers.host_to_device_bytes << " registry_d2h=" << transfers.device_to_host_bytes
              << '\n' << std::flush;
}
} // namespace

int main(int argc, char** argv) try {
    const auto args = cli::collect_arguments(argc, argv);
    cli::validate(args, {"--skip-context"}, {"--resume", "--microbatches", "--scenario"});
    const std::filesystem::path checkpoint = cli::required(args, "--resume");
    const auto optimizer = checkpoint.parent_path() / (checkpoint.stem().string() + "_adamw" + checkpoint.extension().string());
    const auto state = load_training_state(checkpoint.string() + ".data");
    check(file_fingerprint(checkpoint) == state.configuration.at("model_fingerprint") &&
          file_fingerprint(optimizer) == state.configuration.at("optimizer_fingerprint"), "Checkpoint hashes differ");
    const auto start = Clock::now();
    cli::Arguments restored{"audit"};
    restore_configuration_arguments(restored, state.configuration);
    const auto input = dataset_input(restored, state.corpus_path);
    check(input.parquet, "This dataset audit requires an article Parquet checkpoint");
    auto dataset = load_parquet_dataset(input.options, input.articles);
    check(dataset.fingerprint == state.configuration.at("dataset_fingerprint"), "Dataset fingerprint differs");
    const auto tokenizer = BPETokenizer::load(state.tokenizer_path);
    check(file_fingerprint(state.tokenizer_path) == state.configuration.at("tokenizer_fingerprint"), "Tokenizer hash differs");
    const auto validation_docs = validation_documents(dataset);
    auto training = encode_articles(tokenizer, dataset.training, 4);
    auto validation = encode_articles(tokenizer, dataset.validation, 4);
    const auto labels = describe("train", dataset.training, training);
    describe("dev", dataset.validation, validation);
    print_article_stats(std::cout, dataset);
    const auto length = cli::size_value(restored, "--context-length", 256);
    const auto batch = cli::size_value(restored, "--batch-size", 4);
    const auto seed = cli::size_value(restored, "--seed", 42, 0);
    const auto overlap = cli::size_value(restored, "--window-overlap", length / 2, 0);
    const auto bucket = cli::size_value(restored, "--length-bucket", 0, 0);
    for (const auto candidate_overlap : {std::size_t{0}, length / 4, length / 2, 3 * length / 4}) {
        TextDataLoader candidate(training, {}, length, batch, static_cast<std::uint32_t>(seed), false, candidate_overlap);
        std::size_t real = 0, sup = 0;
        for (std::size_t i = 0; i < candidate.training_sample_count(); ++i) {
            auto w = candidate.training_window_stats(i);
            real += w.real; sup += w.supervised;
        }
        std::cout << "OVERLAP tokens=" << candidate_overlap << " windows=" << candidate.training_sample_count()
                  << " real=" << real << " supervised=" << sup << " reprocessed=" << real - sup << '\n' << std::flush;
    }
    std::vector<TokenizedConversation> overlap_docs;
    for (std::size_t i = 0; i < 16; ++i) {
        auto j = i * training.size() / 16;
        while (j < training.size() && (training[j].ids.size() < 300 || training[j].ids.size() > 600)) ++j;
        if (j < training.size()) overlap_docs.push_back(training[j]);
    }
    TextDataLoader loader(std::move(training), std::move(validation), length, batch, static_cast<std::uint32_t>(seed), true, overlap, bucket);
    dataset = {};
    loader.restore_state(state.data);
    coverage(loader, state, labels);
    std::cout << "DATA_SETUP seconds=" << secs(start) << '\n' << std::flush;
    const auto measured = cli::size_value(args, "--microbatches", 32);
    if (measured > 64) throw std::invalid_argument("Limit the benchmark to at most 64 measured microbatches per scenario");
    const auto order = std::span(state.data.training_order).subspan(state.data.training_cursor);
    check(order.size() >= (2 + measured) * batch, "Too few windows before end of epoch");
    const auto only = cli::value(args, "--scenario", "all");
    if (!cli::has(args, "--skip-context")) {
        const auto catalog = make_validation_catalog(loader, validation_docs, state.configuration.at("dataset_fingerprint"),
            state.configuration.at("tokenizer_fingerprint"), state.configuration.at("template") + ":assistant-only=0" +
                (overlap == length / 2 ? "" : ":overlap=" + std::to_string(overlap)));
        const std::filesystem::path path = state.configuration.at("--validation-manifest");
        check(file_fingerprint(path) == state.configuration.at("validation_manifest_fingerprint"), "Manifest hash differs");
        const ValidationOptions opts{state.configuration.at("--validation-mode"),
            std::stoull(state.configuration.at("--validation-samples")), std::stoull(state.configuration.at("--validation-seed"))};
        const auto manifest = prepare_validation(loader, catalog, opts, path);
        GPT model = GPT::load(checkpoint);
        cuda::set_engine(cuda::Engine::fp32);
        context_probe(model, loader, manifest);
        if (only != "context") {
            numeric_probe(model, loader.training_batch(order.first(batch)));
            if (!overlap_docs.empty()) overlap_probe(model, overlap_docs, length, batch);
        }
    }
    bool found = only == "context";
    for (const auto& spec : cases) if (only == "all" || only == spec.name) {
        found = true;
        benchmark(checkpoint, optimizer, loader, order, spec, measured);
    }
    check(found, "Unknown benchmark scenario");
    return 0;
} catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
}
