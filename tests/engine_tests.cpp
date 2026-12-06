#include "mini_gpt/training_batch.hpp"
#include "mini_gpt/training_step.hpp"
#include "mini_gpt/cross_entropy.hpp"
#ifdef MINI_GPT_ENABLE_CUDA
#include "mini_gpt/cuda/engine.cuh"
#endif
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace mini_gpt;
void check(bool condition, const char* msg) { if (!condition) throw std::runtime_error(msg); }
void near(double a, double b, double tolerance) {
    check(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= tolerance, "Unexpected numerical difference");
}
void compare(GPT& a, GPT& b, double grad_tol, double weight_tol) {
    const auto left = gpt_parameters(a);
    const auto right = gpt_parameters(b);
    double maximum = 0;
    for (std::size_t p = 0; p < left.size(); ++p) {
        const auto g0 = std::as_const(*left[p].gradient).data(), g1 = std::as_const(*right[p].gradient).data();
        const auto w0 = std::as_const(*left[p].parameter).data(), w1 = std::as_const(*right[p].parameter).data();
        for (std::size_t i = 0; i < g0.size(); ++i) {
            near(g0[i], g1[i], grad_tol);
            near(w0[i], w1[i], weight_tol);
            maximum = std::max(maximum, std::abs(double(g0[i]) - g1[i]));
        }
    }
    std::cout << " max_gradient_difference=" << maximum << '\n';
}
std::vector<TokenizedConversation> fixture() {
    const BPETokenizer tokenizer(260);
    const std::vector<Conversation> conversations{
        Conversation{"a", {{MessageRole::user, "Hola"}, {MessageRole::assistant, "Bien"}}},
        Conversation{"b", {{MessageRole::system, "Breve"}, {MessageRole::user, "Casa"}, {MessageRole::assistant, "Techo verde"}}},
        Conversation{"c", {{MessageRole::user, "Sí"}, {MessageRole::assistant, "Vale"}}}};
    return encode_conversations(tokenizer, conversations, true);
}
void packing_and_accumulation() {
    const auto docs = fixture();
    TextDataLoader separate(docs, {}, 128, 1, 42, false), together(docs, {}, 128, 3, 42, false);
    const auto large = *together.next_batch();
    const auto packed = arrange_batch(large, BatchLayout::packed);
    const auto trimmed = arrange_batch(large, BatchLayout::trimmed);
    check(packed.batch_size == 1 && packed.seq_len == large.real_tokens && !packed.segment_starts.empty(),
        "Conversation windows were not packed");
    check(packed.supervised_tokens == large.supervised_tokens, "Packing changed supervised count");
    std::vector<SequenceBatch> micros;
    while (auto m = separate.next_batch()) micros.push_back(arrange_batch(std::move(*m), BatchLayout::trimmed));
    check(micros[0].supervised_tokens != micros[1].supervised_tokens, "Fixture must have unequal target counts");

    GPT a(260, 16, 2, 2, 32, 128, 81), b(260, 16, 2, 2, 32, 128, 81), c(260, 16, 2, 2, 32, 128, 81);
    const auto logits = a.forward(packed.inputs, packed.batch_size, packed.seq_len, packed.segment_starts);
    const auto baseline = a.forward(trimmed.inputs, trimmed.batch_size, trimmed.seq_len);
    for (std::size_t pos = 0; pos < packed.seq_len;) {
        const auto begin = pos;
        while (++pos < packed.seq_len && packed.segment_starts[pos] == begin) {}
        std::size_t source = 0;
        while (source < large.batch_size &&
            !std::equal(packed.inputs.begin() + begin, packed.inputs.begin() + pos,
                large.inputs.begin() + source * large.seq_len)) ++source;
        check(source < large.batch_size, "Could not locate packed sequence");
        for (std::size_t t = begin; t < pos; ++t) {
            const auto old = source * large.seq_len + t - begin;
            check(packed.targets[t] == large.targets[old] && packed.mask[t] == large.mask[old], "Packing changed loss targets");
            for (std::size_t v = 0; v < a.vocab_size(); ++v)
                near(logits.data()[t * a.vocab_size() + v],
                    baseline.data()[(source * trimmed.seq_len + t - begin) * a.vocab_size() + v], 3e-6);
        }
    }
    // The second segment must be invariant to changes in the first one.
    auto changed = packed.inputs;
    changed[0] = 42;
    const auto other = a.forward(changed, packed.batch_size, packed.seq_len, packed.segment_starts);
    for (std::size_t p = 0; p < packed.seq_len; ++p) if (packed.segment_starts[p] != 0)
        for (std::size_t v = 0; v < a.vocab_size(); ++v)
            near(logits.data()[p * a.vocab_size() + v], other.data()[p * a.vocab_size() + v], 1e-7);

    AdamWConfig config;
    config.weight_decay = .01F;
    AdamW oa(a, config), ob(b, config), oc(c, config);
    double scale = 1;
    const auto ma = train_update(a, oa, std::span(&large, 1), .1, scale, config.learning_rate);
    const auto mb = train_update(b, ob, micros, .1, scale, config.learning_rate);
    const auto mc = train_update(c, oc, std::span(&packed, 1), .1, scale, config.learning_rate);
    near(ma.loss, mb.loss, 2e-6);
    near(ma.loss, mc.loss, 2e-6);
    near(ma.norm_before, mb.norm_before, 2e-6);
    near(ma.norm_before, mc.norm_before, 2e-6);
    near(gradient_global_norm(oa.parameters()), .1, 2e-7);
    check(mb.microsteps == micros.size() && ob.step_count() == 1 && oc.step_count() == 1, "AdamW must step once");
    check(ma.supervised == mb.supervised && ma.supervised == mc.supervised, "Supervision count changed");
    std::cout << "accumulation loss=" << mb.loss << " targets=" << mb.supervised;
    compare(a, b, 2e-6, 4e-6);
    std::cout << "packed loss=" << mc.loss << " positions=" << mc.positions;
    compare(a, c, 2e-6, 4e-6);
}
void schedules_and_sampler() {
    const LearningRateSchedule schedule{.01, .001, 2, 4};
    near(schedule.rate(0), .0055, 1e-15);
    near(schedule.rate(1), .01, 1e-15);
    check(schedule.rate(2) < schedule.rate(1) && schedule.rate(2) > schedule.rate(3), "Cosine schedule decreasing");
    near(schedule.rate(5), .001, 1e-15);
    near(schedule.rate(999), .001, 1e-15);
    const LearningRateSchedule constant{.0003, 0, 0, 0};
    near(constant.rate(22408), .0003, 1e-10);
    const auto docs = fixture();
    for (std::size_t overlap : {0U, 4U, 8U, 12U}) {
        TextDataLoader loader(docs, docs, 16, 2, 42, true, overlap, 4);
        std::size_t expected = 0, observed = 0;
        for (const auto& d : docs)
            expected += std::count(d.supervision.begin() + 1, d.supervision.end(), 1);
        for (std::size_t i = 0; i < loader.training_sample_count(); ++i)
            observed += loader.training_window_stats(i).supervised;
        check(expected == observed, "Overlap lost or duplicated a supervised position");
        const auto before = loader.state();
        auto a = loader.next_batch();
        loader.restore_state(before);
        auto b = loader.next_batch();
        check(a && b && a->inputs == b->inputs && a->mask == b->mask, "Sampler restore changed bucketed batches");
    }
}

#ifdef MINI_GPT_ENABLE_CUDA
void fp16_overflow_replays_update() {
    GPT model(256, 64, 4, 1, 256, 32, 33);
    auto weights = model.output_weights().data();
    for (std::size_t i = 0; i < weights.size(); ++i)
        weights[i] = static_cast<float>(static_cast<int>((i * 104729 + i / 256) % 101) - 50) / 2;
    SequenceBatch batch;
    batch.batch_size = 4;
    batch.seq_len = 32;
    batch.inputs.resize(128);
    batch.targets.resize(128);
    batch.mask.resize(128);
    batch.mask[0] = 1;
    batch.supervised_tokens = 1;
    batch.real_tokens = 128;
    for (std::size_t i = 0; i < batch.inputs.size(); ++i) batch.inputs[i] = static_cast<std::uint32_t>(i);
    cuda::set_engine(cuda::Engine::fp32);
    const auto logits = model.forward(batch.inputs, 4, 32);
    const auto row = logits.data().first(256);
    batch.targets[0] = static_cast<std::uint32_t>(std::min_element(row.begin(), row.end()) - row.begin());
    const auto loss = cross_entropy(logits, batch.targets, batch.mask);
    check(loss > 20, "Overflow fixture needs target probability near zero");
    AdamW optimizer(model);
    cuda::set_engine(cuda::Engine::fp16);
    double scale = 65536;
    const auto update = train_update(model, optimizer, std::span(&batch, 1), 1, scale, 0.0003);
    check(update.overflow_retries > 0 && scale < 65536 && optimizer.step_count() == 1,
        "FP16 overflow must replay without advancing AdamW");
    near(gradient_global_norm(optimizer.parameters()), 1, 2e-6);
    std::cout << "fp16 overflow_retries=" << update.overflow_retries << " committed_scale=" << scale << '\n';
    cuda::set_engine(cuda::Engine::reference);
}

void mixed_precision() {
    const auto docs = fixture();
    TextDataLoader loader(docs, {}, 128, 3, 42, false);
    const auto batch = *loader.next_batch();
    GPT fp(260, 64, 4, 2, 256, 128, 19), half(260, 64, 4, 2, 256, 128, 19);
    AdamW first(fp), second(half);
    double scale = 1;
    cuda::set_engine(cuda::Engine::fp32);
    const auto a = train_update(fp, first, std::span(&batch, 1), 1, scale, 0.0003);
    cuda::set_engine(cuda::Engine::fp16);
    scale = 128;
    const auto b = train_update(half, second, std::span(&batch, 1), 1, scale, 0.0003);
    near(a.loss, b.loss, 0.002);
    near(a.norm_before, b.norm_before, 0.005);
    check(b.overflow_retries == 0 && second.step_count() == 1, "Mixed update unexpectedly retried");
    std::cout << "fp16 loss_difference=" << b.loss - a.loss;
    compare(fp, half, .001, .0006);
    cuda::set_engine(cuda::Engine::reference);
}
#endif
}

int main() try {
    schedules_and_sampler();
    packing_and_accumulation();
#ifdef MINI_GPT_ENABLE_CUDA
    cuda::set_engine(cuda::Engine::fp32);
    packing_and_accumulation();
    mixed_precision();
    fp16_overflow_replays_update();
#endif
    std::cout << "PASS schedule, packing, loss normalization and update tests\n" << std::flush;
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
}
