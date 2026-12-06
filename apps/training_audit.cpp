#include "audit_reference.hpp"
#include "mini_gpt/adamw.hpp"
#include "mini_gpt/cli.hpp"
#include "mini_gpt/conversation.hpp"
#include "mini_gpt/cross_entropy.hpp"
#include "mini_gpt/data_loader.hpp"
#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/inference.hpp"
#include "mini_gpt/training_state.hpp"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <unordered_map>
#include <unordered_set>

namespace {
using namespace mini_gpt;
void require(bool condition, const std::string& message) { if (!condition) throw std::runtime_error(message); }
struct Range { MessageRole role; std::size_t header, begin, end; };
struct Encoded { TokenizedConversation tokens; std::vector<Range> ranges; };
struct Window { std::size_t conversation, start, length, first_target; };
struct Stats {
    long double sum = 0;
    std::size_t count = 0, correct = 0;
    void add(double loss, bool top1 = false) { sum += loss; ++count; correct += top1 ? 1 : 0; }
    double mean() const { return count ? static_cast<double>(sum / count) : 0; }
};
std::ofstream metrics;
void metric(const std::string& key, double value) {
    metrics << key << ',' << std::setprecision(17) << value << '\n'; metrics.flush();
    std::cout << key << '=' << std::setprecision(10) << value << std::endl;
}
std::string printable(std::string_view text, std::size_t limit = 5000) {
    constexpr char hex[] = "0123456789ABCDEF";
    std::string out;
    bool valid = true;
    try { static_cast<void>(utf8_codepoint_count(text)); } catch (...) { valid = false; }
    for (unsigned char c : text.substr(0, limit)) {
        if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c >= 32 && (c < 127 || valid)) out += static_cast<char>(c);
        else { out += "\\x"; out += hex[c >> 4]; out += hex[c & 15]; }
    }
    return out;
}
Encoded independently_encode(const BPETokenizer& tokenizer, const Conversation& conversation,
    std::unordered_map<std::string, std::vector<std::uint32_t>>& systems, bool assistant_only) {
    Encoded result;
    const auto add = [&](std::span<const std::uint32_t> ids, bool mask) {
        result.tokens.ids.insert(result.tokens.ids.end(), ids.begin(), ids.end());
        result.tokens.supervision.insert(result.tokens.supervision.end(), ids.size(), mask ? 1 : 0);
    };
    const auto control = [&](std::uint32_t id, bool mask) { add(std::span(&id, 1), mask); };
    for (const auto& message : conversation.messages) {
        const bool assistant = message.role == MessageRole::assistant;
        const auto header = result.tokens.ids.size();
        control(assistant ? BPETokenizer::assistant_id : BPETokenizer::user_id, !assistant_only);
        const auto begin = result.tokens.ids.size();
        const auto text = std::string(" ") + (message.role == MessageRole::system ? "[system]\n" : "") + message.content + " ";
        if (message.role == MessageRole::system) {
            auto it = systems.find(text);
            if (it == systems.end()) it = systems.emplace(text, tokenizer.encode_text(text)).first;
            add(it->second, !assistant_only);
        } else add(tokenizer.encode_text(text), !assistant_only || assistant);
        const auto end = result.tokens.ids.size();
        result.ranges.push_back({message.role, header, begin, end});
        control(BPETokenizer::eot_id, !assistant_only || assistant);
        add(tokenizer.encode_text("\n"), !assistant_only);
    }
    control(BPETokenizer::end_id, true);
    return result;
}
std::vector<Encoded> prepare(const BPETokenizer& tokenizer, const std::vector<Conversation>& conversations,
    bool assistant_only, const std::string& name) {
    std::vector<Encoded> out; out.reserve(conversations.size());
    std::unordered_map<std::string, std::vector<std::uint32_t>> systems;
    for (std::size_t i = 0; i < conversations.size(); ++i) {
        out.push_back(independently_encode(tokenizer, conversations[i], systems, assistant_only));
        if (i < 32 || i % 1000 == 0) {
            const auto production = encode_conversation(tokenizer, conversations[i], assistant_only);
            require(production.ids == out.back().tokens.ids && production.supervision == out.back().tokens.supervision,
                "Independent role/template/mask mismatch: " + conversations[i].id);
        }
        if (i % 4000 == 0) std::cout << "Tokenizing " << name << ' ' << i << '/' << conversations.size() << std::endl;
    }
    return out;
}
std::vector<Window> windows(const std::vector<Encoded>& conversations, std::size_t context) {
    std::vector<Window> out;
    for (std::size_t c = 0; c < conversations.size(); ++c) {
        const auto& tokens = conversations[c].tokens;
        std::vector<unsigned char> visits(tokens.ids.size(), 0);
        std::size_t next = 1;
        while (next < tokens.ids.size()) {
            const auto begin = next == 1 ? 0 : next - 1 - context / 2;
            const auto end = std::min(tokens.ids.size() - 1, begin + context);
            bool active = false;
            for (auto target = next; target <= end; ++target) {
                if (tokens.supervision[target]) { active = true; ++visits[target]; }
            }
            if (active) out.push_back({c, begin, end - begin, next});
            next = end + 1;
        }
        for (std::size_t target = 1; target < visits.size(); ++target)
            require(visits[target] == tokens.supervision[target], "A supervised target was lost or duplicated");
    }
    return out;
}
std::vector<TokenizedConversation> token_copies(const std::vector<Encoded>& conversations) {
    std::vector<TokenizedConversation> result; result.reserve(conversations.size());
    for (const auto& conversation : conversations) result.push_back(conversation.tokens);
    return result;
}
void verify_batch(const SequenceBatch& batch, const std::vector<Encoded>& encoded,
    const std::vector<Window>& reference, std::span<const std::size_t> order) {
    std::size_t real = 0, supervised = 0;
    for (std::size_t sample = 0; sample < batch.batch_size; ++sample) {
        const auto& window = reference.at(order[sample]);
        const auto& conversation = encoded[window.conversation].tokens;
        for (std::size_t p = 0; p < batch.seq_len; ++p) {
            const auto index = sample * batch.seq_len + p;
            if (p >= window.length) { require(batch.mask[index] == 0, "Padding is supervised"); continue; }
            require(batch.inputs[index] == conversation.ids[window.start + p] &&
                batch.targets[index] == conversation.ids[window.start + p + 1], "Incorrect one-token target shift");
            const auto target = window.start + p + 1;
            const bool active = target >= window.first_target && conversation.supervision[target];
            require((batch.mask[index] != 0) == active, "Incorrect assistant/overlap mask");
            ++real; supervised += active ? 1 : 0;
        }
    }
    require(real == batch.real_tokens && supervised == batch.supervised_tokens, "Batch count mismatch");
}
std::uint64_t ngram(std::span<const std::uint32_t> ids) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (auto id : ids) { hash ^= id; hash *= 1099511628211ULL; }
    return hash;
}
std::vector<bool> profile_dataset(const ConversationDataset& dataset, const BPETokenizer& tokenizer,
    const std::vector<Encoded>& training, const std::vector<Encoded>& validation, const std::filesystem::path& output) {
    // Keep literal strings so answer overlap is established by byte equality, not a digest collision.
    std::unordered_map<std::string, std::string> answers;
    std::vector<bool> repeated(validation.size(), false);
    std::unordered_set<std::uint64_t> phrases;
    std::map<std::string, std::size_t> suffixes;
    std::vector<std::size_t> frequency(tokenizer.vocab_size(), 0);
    std::set<std::string> systems;
    std::size_t min_question_bytes = std::numeric_limits<std::size_t>::max(), max_question_bytes = 0;
    std::size_t question_bytes = 0, questions = 0, greetings = 0, multi_turn = 0;
    for (std::size_t i = 0; i < training.size(); ++i) {
        std::size_t assistant_turns = 0;
        for (const auto& message : dataset.training[i].messages) {
            if (message.role == MessageRole::system) systems.insert(message.content);
            if (message.role == MessageRole::assistant) ++assistant_turns;
            if (message.role == MessageRole::user) {
                min_question_bytes = std::min(min_question_bytes, message.content.size());
                max_question_bytes = std::max(max_question_bytes, message.content.size());
                question_bytes += message.content.size(); ++questions;
                greetings += message.content == "hola" || message.content == "Hola" ? 1 : 0;
            }
        }
        multi_turn += assistant_turns > 1 ? 1 : 0;
        for (const auto& message : dataset.training[i].messages) if (message.role == MessageRole::assistant) {
            answers.emplace(message.content, dataset.training[i].id);
            if (const auto p = message.content.find("**Comprobación final:**"); p != std::string::npos)
                ++suffixes[message.content.substr(p)];
        }
        const auto& item = training[i];
        for (const auto& range : item.ranges) if (range.role == MessageRole::assistant)
            for (auto p = range.begin; p + 8 <= range.end; ++p)
                phrases.insert(ngram(std::span(item.tokens.ids).subspan(p, 8)));
    }
    std::size_t repeated_answers = 0, assistant_tokens = 0, covered = 0, control = 0, bytes = 0;
    std::ofstream overlaps(output / "answer_overlap.csv");
    overlaps << "validation_id,matching_training_id,answer_bytes\n";
    for (std::size_t i = 0; i < validation.size(); ++i) {
        for (const auto& message : dataset.validation[i].messages) if (message.role == MessageRole::assistant) {
            if (const auto match = answers.find(message.content); match != answers.end()) {
                repeated[i] = true; ++repeated_answers;
                overlaps << dataset.validation[i].id << ',' << match->second << ',' << message.content.size() << '\n';
            }
        }
        const auto& item = validation[i];
        std::vector<bool> matched(item.tokens.ids.size(), false);
        for (const auto& range : item.ranges) if (range.role == MessageRole::assistant) {
            for (auto p = range.begin; p + 8 <= range.end; ++p)
                if (phrases.contains(ngram(std::span(item.tokens.ids).subspan(p, 8))))
                    for (auto j = p; j < p + 8; ++j) matched[j] = true;
            for (auto p = range.begin; p < range.end; ++p) { ++assistant_tokens; covered += matched[p] ? 1 : 0; }
        }
        for (std::size_t p = 1; p < item.tokens.ids.size(); ++p) if (item.tokens.supervision[p]) {
            const auto id = item.tokens.ids[p]; ++frequency[id];
            if (id == BPETokenizer::eot_id || id == BPETokenizer::end_id) ++control;
            else bytes += tokenizer.token(id).size();
        }
    }
    std::size_t longest = 0, most_common_suffix = 0;
    for (const auto& token : tokenizer.vocabulary()) longest = std::max(longest, token.size());
    for (const auto& [suffix, count] : suffixes) most_common_suffix = std::max(most_common_suffix, count);
    const auto targets = std::accumulate(frequency.begin(), frequency.end(), std::size_t{0});
    metric("training_conversations", static_cast<double>(dataset.training.size()));
    metric("training_distinct_answers", static_cast<double>(answers.size()));
    metric("training_distinct_system_messages", static_cast<double>(systems.size()));
    metric("training_multi_turn_conversations", static_cast<double>(multi_turn));
    metric("training_questions_exact_hola", static_cast<double>(greetings));
    metric("training_min_question_bytes", static_cast<double>(min_question_bytes));
    metric("training_mean_question_bytes", questions ? static_cast<double>(question_bytes) / questions : 0);
    metric("training_max_question_bytes", static_cast<double>(max_question_bytes));
    metric("validation_conversations", static_cast<double>(dataset.validation.size()));
    metric("validation_exact_answers_in_train", static_cast<double>(repeated_answers));
    metric("validation_answer_token_8gram_coverage", assistant_tokens ? static_cast<double>(covered) / assistant_tokens : 0);
    metric("distinct_train_answer_8grams", static_cast<double>(phrases.size()));
    metric("largest_exact_final_boilerplate_count_train", static_cast<double>(most_common_suffix));
    metric("vocab_longest_token_bytes", static_cast<double>(longest));
    metric("validation_supervised_tokens_unique", static_cast<double>(targets));
    metric("validation_supervised_control_tokens", static_cast<double>(control));
    metric("validation_mean_bytes_per_text_target", targets > control ? static_cast<double>(bytes) / (targets - control) : 0);
    std::vector<std::size_t> order(frequency.size()); std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](auto a, auto b) { return frequency[a] > frequency[b]; });
    std::ofstream text(output / "token_frequency.txt");
    for (std::size_t i = 0; i < std::min<std::size_t>(30, order.size()); ++i) {
        const auto id = order[i]; text << id << '\t' << frequency[id] << '\t' << tokenizer.token(static_cast<std::uint32_t>(id)).size()
            << '\t' << printable(tokenizer.token(static_cast<std::uint32_t>(id)), 200) << '\n';
    }
    return repeated;
}
void small_overfit(const std::filesystem::path& output) {
    const std::vector<Conversation> conversations{{"red", {{MessageRole::user, "Pide rojo"}, {MessageRole::assistant, "rojo"}}},
        {"blue", {{MessageRole::user, "Pide azul"}, {MessageRole::assistant, "azul"}}}};
    BPETokenizer tokenizer(280); tokenizer.train_segments(conversation_text_segments(conversations));
    GPT model(tokenizer.vocab_size(), 16, 2, 1, 32, 64, 731);
    TextDataLoader loader(encode_conversations(tokenizer, conversations, true), {}, 32, 2, 42, false);
    const auto batch = *loader.next_batch();
    AdamWConfig config; config.learning_rate = 0.02F; config.weight_decay = 0;
    AdamW optimizer(model, config);
    const auto initial = audit_reference::cross_entropy(model.forward(batch.inputs, batch.batch_size, batch.seq_len), batch.targets, batch.mask).mean;
    std::ofstream csv(output / "overfit.csv"); csv << "step,loss\n0," << initial << '\n';
    double final = initial;
    std::size_t step = 0;
    for (; step < 120; ++step) {
        model.zero_grad(); model.backward(batch.inputs, batch.batch_size, batch.seq_len, batch.targets, batch.mask);
        clip_gradients(optimizer.parameters(), 1); optimizer.step();
        final = audit_reference::cross_entropy(model.forward(batch.inputs, batch.batch_size, batch.seq_len), batch.targets, batch.mask).mean;
        csv << step + 1 << ',' << final << '\n';
        if (final < 0.04) { ++step; break; }
    }
    metric("overfit_initial", initial); metric("overfit_final", final); metric("overfit_steps", static_cast<double>(step));
    require(final < initial / 10, "Tiny corpus did not overfit");
    std::ofstream generations(output / "overfit_generations.txt");
    for (const auto& conversation : conversations) {
        GenerationConfig generation; generation.max_new_tokens = 12; generation.stop_condition = StopCondition::end_of_turn;
        const auto answer = tokenizer.decode(model.generate(encode_chat_turn(tokenizer, conversation.messages[0].content), generation));
        generations << conversation.messages[0].content << " => " << printable(answer) << '\n';
        require(answer.find(conversation.messages[1].content) != std::string::npos, "Tiny model ignored distinguishing question");
    }
}
void evaluate(GPT& model, GPT& random, TextDataLoader& loader, const std::vector<Encoded>& validation,
    const std::vector<Window>& reference, const std::vector<bool>& repeated_answers,
    const std::filesystem::path& output, std::size_t limit) {
    loader.reset_validation();
    std::ofstream csv(output / "validation_batches.csv");
    csv << "batch,windows,supervised,excluded,padding,trained_loss,reference_loss,random_loss\n";
    std::vector<std::size_t> order(reference.size()); std::iota(order.begin(), order.end(), 0);
    std::vector<std::size_t> selected(validation.size()); std::iota(selected.begin(), selected.end(), 0);
    std::mt19937 rng(42); std::shuffle(selected.begin(), selected.end(), rng); selected.resize(std::min<std::size_t>(32, selected.size()));
    const std::set<std::size_t> sample_conversations(selected.begin(), selected.end());
    std::map<std::string, Stats> statistics;
    double max_error = 0, max_abs_logit = 0;
    std::size_t seen = 0, number = 0;
    std::set<std::size_t> prefix_conversations;
    std::set<std::size_t> prefix20_conversations;
    while (const auto batch = loader.next_validation_batch()) {
        if (limit && seen >= limit) break;
        const auto batch_order = std::span(order).subspan(seen, batch->batch_size);
        verify_batch(*batch, validation, reference, batch_order);
        const Tensor logits = model.forward(batch->inputs, batch->batch_size, batch->seq_len);
        const auto oracle = audit_reference::cross_entropy(logits, batch->targets, batch->mask);
        const auto production = cross_entropy(logits, batch->targets, batch->mask);
        const auto untrained = audit_reference::cross_entropy(random.forward(batch->inputs, batch->batch_size, batch->seq_len), batch->targets, batch->mask);
        max_error = std::max(max_error, std::abs(oracle.mean - production));
        require(std::abs(oracle.mean - production) < 2e-5 + 1e-6 * std::abs(oracle.mean), "Trained CE differs from independent oracle");
        for (auto value : logits.data()) max_abs_logit = std::max(max_abs_logit, std::abs(static_cast<double>(value)));
        auto blank_question = batch->inputs, blank_answer = batch->inputs;
        std::vector<std::uint8_t> sampled_mask = batch->mask;
        for (std::size_t s = 0; s < batch->batch_size; ++s) {
            const auto& window = reference[seen + s];
            const auto& item = validation[window.conversation];
            if (seen + s < 16) prefix_conversations.insert(window.conversation);
            if (seen + s < 20) prefix20_conversations.insert(window.conversation);
            for (std::size_t p = 0; p < batch->seq_len; ++p) {
                const auto index = s * batch->seq_len + p;
                if (!sample_conversations.contains(window.conversation)) sampled_mask[index] = 0;
                if (p >= window.length) continue;
                for (const auto& range : item.ranges) if (window.start + p >= range.begin && window.start + p < range.end) {
                    if (range.role == MessageRole::user) blank_question[index] = 'x';
                    if (range.role == MessageRole::assistant) blank_answer[index] = 'x';
                }
                if (!batch->mask[index]) continue;
                const auto target = window.start + p + 1;
                const auto begin = logits.data().begin() + static_cast<std::ptrdiff_t>(index * model.vocab_size());
                const auto best = static_cast<std::uint32_t>(std::max_element(begin, begin + model.vocab_size()) - begin);
                statistics["trained_full"].add(oracle.positions[index], best == batch->targets[index]);
                statistics[repeated_answers[window.conversation] ? "answer_seen_in_train" : "answer_not_seen_in_train"].add(oracle.positions[index]);
                statistics["random_full"].add(untrained.positions[index]);
                if (seen + s < 16) {
                    statistics["trained_prefix16"].add(oracle.positions[index]); statistics["random_prefix16"].add(untrained.positions[index]);
                }
                if (seen + s < 20) {
                    statistics["trained_prefix20"].add(oracle.positions[index]); statistics["random_prefix20"].add(untrained.positions[index]);
                }
                if (sampled_mask[index]) statistics["ablation_original"].add(oracle.positions[index]);
                if (batch->targets[index] == BPETokenizer::eot_id || batch->targets[index] == BPETokenizer::end_id)
                    statistics["trained_terminators"].add(oracle.positions[index]);
                else statistics["trained_text"].add(oracle.positions[index]);
                const Range* previous_user = nullptr;
                for (const auto& range : item.ranges) {
                    if (range.role == MessageRole::user) previous_user = &range;
                    if (range.role == MessageRole::assistant && target >= range.begin && target < range.end) {
                        statistics[target - range.begin < 8 ? "trained_first8_answer" : "trained_answer_rest"].add(oracle.positions[index]);
                        if (previous_user && window.start >= previous_user->end)
                            statistics["trained_question_absent"].add(oracle.positions[index]);
                    }
                }
            }
        }
        if (std::find(sampled_mask.begin(), sampled_mask.end(), 1) != sampled_mask.end()) {
            const auto no_question = audit_reference::cross_entropy(model.forward(blank_question, batch->batch_size, batch->seq_len), batch->targets, sampled_mask);
            const auto no_answer = audit_reference::cross_entropy(model.forward(blank_answer, batch->batch_size, batch->seq_len), batch->targets, sampled_mask);
            auto wrong = batch->targets;
            for (auto& id : wrong) id = static_cast<std::uint32_t>((id + 17) % model.vocab_size());
            const auto corrupted = audit_reference::cross_entropy(logits, wrong, sampled_mask);
            for (std::size_t i = 0; i < sampled_mask.size(); ++i) if (sampled_mask[i]) {
                statistics["question_removed"].add(no_question.positions[i]);
                statistics["answer_history_removed"].add(no_answer.positions[i]);
                statistics["targets_corrupted"].add(corrupted.positions[i]);
            }
        }
        csv << number << ',' << batch->batch_size << ',' << batch->supervised_tokens << ','
            << batch->inputs.size() - batch->supervised_tokens << ',' << batch->inputs.size() - batch->real_tokens << ','
            << std::setprecision(12) << production << ',' << oracle.mean << ',' << untrained.mean << '\n';
        seen += batch->batch_size; ++number;
        if (number % 100 == 0) std::cout << "Evaluating validation windows " << seen << '/' << reference.size() << std::endl;
    }
    for (const auto& [name, stats] : statistics) { metric(name + "_loss", stats.mean()); metric(name + "_tokens", static_cast<double>(stats.count)); }
    metric("trained_full_perplexity", std::exp(statistics["trained_full"].mean()));
    metric("trained_full_top1_accuracy", static_cast<double>(statistics["trained_full"].correct) / statistics["trained_full"].count);
    metric("prefix16_conversations", static_cast<double>(prefix_conversations.size()));
    metric("prefix20_conversations", static_cast<double>(prefix20_conversations.size()));
    metric("trained_prefix20_perplexity", std::exp(statistics["trained_prefix20"].mean()));
    metric("oracle_max_actual_checkpoint_error", max_error); metric("max_abs_checkpoint_logit", max_abs_logit);
}
void generations(const GPT& model, const BPETokenizer& tokenizer, const std::string& system,
    const std::filesystem::path& output) {
    std::ofstream text(output / "generations.txt");
    const std::pair<std::string, std::string> probes[]{{"hola", " ¡Hola!"},
        {"Responde únicamente con la palabra AZUL.", " AZUL"}, {"¿Cuánto es 2 + 2? Responde solo el número.", " 4"},
        {"Traduce al español la palabra inglesa cat.", " gato"}};
    for (bool with_system : {false, true}) for (const auto& [question, expected] : probes) {
        const auto prompt = encode_chat_turn(tokenizer, question, with_system ? system : "");
        GenerationConfig config; config.max_new_tokens = 24; config.stop_condition = StopCondition::end_of_turn;
        const auto generated = tokenizer.decode(model.generate(prompt, config));
        const auto loss = evaluate_continuation(model, prompt, tokenizer.encode_text(expected)).loss;
        text << "system=" << with_system << " question=" << question << '\n'
            << "generated=" << printable(generated) << '\n' << "expected=" << expected << " NLL=" << loss << "\n\n";
        text.flush();
    }
}
}
int main(int argc, char** argv) {
    try {
        const auto started = std::chrono::steady_clock::now();
        const auto args = mini_gpt::cli::collect_arguments(argc, argv);
        if (cli::has(args, "--help")) {
            std::cout << "training_audit --model <checkpoint.bin> --output <new-directory> [--validation-limit N]\n"
                << "Reads checkpoint/data without modifying them, compares an independent CE oracle and a random model,\n"
                << "profiles answer overlap/masks, and overfits a separate tiny synthetic model (at most 120 steps).\n"
                << "Validation limit counts windows; 0 evaluates all. Exact batch replay currently requires epoch 1.\n";
            return 0;
        }
        cli::validate(args, {"--help"}, {"--model", "--output", "--validation-limit"});
        const std::filesystem::path checkpoint = cli::required(args, "--model");
        const std::filesystem::path output = cli::required(args, "--output");
        require(!std::filesystem::exists(output), "Audit output exists; choose a fresh directory");
        require(std::filesystem::create_directories(output), "Cannot create audit output");
        metrics.open(output / "metrics.csv"); metrics << "metric,value\n";
        const auto state = load_training_state(checkpoint.string() + ".data");
        cli::Arguments options{"audit"}; restore_configuration_arguments(options, state.configuration);
        const auto input = dataset_input(options, state.corpus_path);
        require(input.conversational, "This audit command expects a conversational checkpoint");
        const BPETokenizer tokenizer = BPETokenizer::load(state.tokenizer_path);
        require(file_fingerprint(checkpoint) == state.configuration.at("model_fingerprint"), "Checkpoint fingerprint mismatch");
        require(file_fingerprint(state.tokenizer_path) == state.configuration.at("tokenizer_fingerprint"), "Vocabulary fingerprint mismatch");
        GPT model = GPT::load(checkpoint);
        const auto optimizer_path = checkpoint.parent_path() / (checkpoint.stem().string() + "_adamw" + checkpoint.extension().string());
        auto optimizer = AdamW::load(optimizer_path, model);
        require(file_fingerprint(optimizer_path) == state.configuration.at("optimizer_fingerprint"), "Optimizer fingerprint mismatch");
        metric("parameters", static_cast<double>(model.parameter_count().total()));
        metric("vocabulary", static_cast<double>(model.vocab_size()));
        metric("optimizer_step", static_cast<double>(optimizer.step_count()));
        metric("learning_rate", optimizer.config().learning_rate); metric("weight_decay", optimizer.config().weight_decay);
        metric("adam_beta1", optimizer.config().beta1); metric("adam_beta2", optimizer.config().beta2);
        metric("adam_epsilon", optimizer.config().epsilon);
        metric("checkpoint_processed_context_tokens", static_cast<double>(state.processed_tokens));
        metric("gradient_clip", cli::float_value(options, "--clip", 1));
        double moment1_squared = 0, moment2_squared = 0;
        for (std::size_t i = 0; i < optimizer.parameter_count(); ++i) {
            for (float value : optimizer.state(i).first_moment.data()) {
                require(std::isfinite(value), "Nonfinite saved first moment"); moment1_squared += static_cast<double>(value) * value;
            }
            for (float value : optimizer.state(i).second_moment.data()) {
                require(std::isfinite(value) && value >= 0, "Invalid saved second moment"); moment2_squared += static_cast<double>(value) * value;
            }
        }
        metric("saved_first_moment_norm", std::sqrt(moment1_squared)); metric("saved_second_moment_norm", std::sqrt(moment2_squared));
        const auto dataset = load_conversation_dataset(input.options);
        require(dataset.fingerprint == state.configuration.at("dataset_fingerprint"), "Dataset fingerprint differs from trained checkpoint");
        std::cout << "Dataset and checkpoint fingerprints verified" << std::endl;
        const auto training = prepare(tokenizer, dataset.training, input.assistant_only, "train");
        const auto validation = prepare(tokenizer, dataset.validation, input.assistant_only, "validation");
        const auto repeated_answers = profile_dataset(dataset, tokenizer, training, validation, output);
        const auto context = cli::size_value(options, "--context-length", 128), batch_size = cli::size_value(options, "--batch-size", 2);
        const auto seed = static_cast<std::uint32_t>(cli::size_value(options, "--seed", 42, 0));
        const auto train_windows = windows(training, context), validation_windows = windows(validation, context);
        TextDataLoader loader(token_copies(training), token_copies(validation), context, batch_size, seed);
        const auto initial_state = loader.state();
        require(loader.training_sample_count() == train_windows.size() && loader.validation_sample_count() == validation_windows.size(), "Window enumeration mismatch");
        require(state.epoch == 1 && initial_state.training_order == state.data.training_order, "Cannot exactly replay initial training order");
        std::ofstream trace(output / "training_batches.csv");
        trace << "step,supervised,excluded,padding,context_tokens,targets_eot,targets_end\n";
        std::size_t count = 0, cursor = 0, active_total = 0, excluded = 0, padding = 0;
        SequenceBatch last;
        while (cursor < state.data.training_cursor) {
            const auto batch = loader.next_batch(); require(batch.has_value(), "Premature epoch end");
            verify_batch(*batch, training, train_windows, std::span(initial_state.training_order).subspan(cursor, batch->batch_size));
            std::size_t eot = 0, end = 0;
            for (std::size_t i = 0; i < batch->mask.size(); ++i) if (batch->mask[i]) {
                eot += batch->targets[i] == BPETokenizer::eot_id ? 1 : 0;
                end += batch->targets[i] == BPETokenizer::end_id ? 1 : 0;
            }
            ++count; active_total += batch->supervised_tokens; excluded += batch->inputs.size() - batch->supervised_tokens;
            padding += batch->inputs.size() - batch->real_tokens;
            trace << count << ',' << batch->supervised_tokens << ',' << batch->inputs.size() - batch->supervised_tokens << ','
                << batch->inputs.size() - batch->real_tokens << ',' << batch->real_tokens << ',' << eot << ',' << end << '\n';
            cursor += batch->batch_size; last = *batch;
        }
        metric("replayed_training_batches", static_cast<double>(count));
        metric("training_supervised_first_run", static_cast<double>(active_total));
        metric("training_excluded_slots_first_run", static_cast<double>(excluded));
        metric("training_padding_first_run", static_cast<double>(padding));
        metric("training_windows_total", static_cast<double>(train_windows.size()));
        metric("validation_windows_total", static_cast<double>(validation_windows.size()));
        metric("last_training_batch_supervised", static_cast<double>(last.supervised_tokens));
        metric("last_training_batch_after_update_loss", audit_reference::cross_entropy(model.forward(last.inputs, last.batch_size, last.seq_len), last.targets, last.mask).mean);
        GPT random(model.vocab_size(), model.embedding_dim(), model.num_heads(), model.num_layers(), model.mlp_hidden_dim(), model.max_seq_len(), seed, model.epsilon());
        evaluate(model, random, loader, validation, validation_windows, repeated_answers, output, cli::size_value(args, "--validation-limit", 0, 0));
        const auto& messages = dataset.training.front().messages;
        const auto system = messages.front().role == MessageRole::system ? messages.front().content : "";
        generations(model, tokenizer, system, output);
        small_overfit(output);
        metric("elapsed_seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        std::cout << "AUDIT COMPLETED: " << output.string() << std::endl;
        return 0;
    } catch (const std::exception& error) { std::cerr << "Audit failed: " << error.what() << std::endl; return 1; }
}
