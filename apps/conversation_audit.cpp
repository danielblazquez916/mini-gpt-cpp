#include "mini_gpt/conversation.hpp"
#include "mini_gpt/cross_entropy.hpp"
#include "mini_gpt/dataset_cli.hpp"
#include "mini_gpt/gpt.hpp"
#include "mini_gpt/training_state.hpp"
#ifdef MINI_GPT_ENABLE_CUDA
#include "mini_gpt/cuda/engine.cuh"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <stdexcept>

namespace {
using namespace mini_gpt;
using Ids = std::vector<std::uint32_t>;
constexpr std::array scenario{"correct", "foreign", "empty_semantics", "shuffled"};

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

struct Pair {
    const Conversation* chat;
    std::string_view question, answer;
    Ids prompt, response;
    std::size_t question_begin, question_end;
    std::size_t question_size() const { return question_end - question_begin; }
};

Pair first_pair(const BPETokenizer& bpe, const Conversation& chat) {
    const auto response = std::ranges::find(chat.messages, MessageRole::assistant, &Message::role);
    require(response != chat.messages.end() && response != chat.messages.begin(), "Missing first assistant turn");
    const auto history = std::span(chat.messages.begin(), response);
    auto prefix = encode_chat_prefix(bpe, history);
    if (history.size() == 1)
        require(prefix == encode_chat_turn(bpe, history.back().content), "Training and chat prefix differ");
    const auto user = std::find(prefix.rbegin(), prefix.rend(), BPETokenizer::user_id);
    const auto begin = static_cast<std::size_t>(user.base() - prefix.begin());
    const auto end = static_cast<std::size_t>(std::find(prefix.begin() + begin, prefix.end(),
        BPETokenizer::eot_id) - prefix.begin());
    require(begin < end && end < prefix.size(), "Invalid question span");
    auto body = encode_assistant_body(bpe, response->content);
    // Verify against the training serializer, including all byte-BPE boundary spaces.
    const Conversation reference{chat.id, {chat.messages.begin(), response + 1}};
    const auto trained = encode_conversation(bpe, reference).ids;
    require(std::ranges::equal(prefix, std::span(trained).first(prefix.size())) &&
        std::ranges::equal(body, std::span(trained).subspan(prefix.size(), body.size())) &&
        trained[prefix.size() + body.size()] == BPETokenizer::eot_id, "Teacher-forced span differs from training");
    return {&chat, history.back().content, response->content, std::move(prefix), std::move(body), begin, end};
}

std::string csv_field(std::string_view value) {
    std::string out = "\"";
    for (char c : value) {
        out += c;
        if (c == '"') out += '"';
    }
    return out + '"';
}

std::string snippet(std::string_view value, std::size_t limit = 200) {
    auto last = std::min(limit, value.size());
    while (last < value.size() && (static_cast<unsigned char>(value[last]) & 0xc0) == 0x80) --last;
    std::string text(value.substr(0, last));
    for (char& c : text) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    if (last < value.size()) text += "…";
    return text;
}

void print_ids(std::string_view label, std::span<const std::uint32_t> ids) {
    std::cout << label;
    for (auto id : ids) std::cout << ' ' << id;
    std::cout << '\n';
}

std::array<double, 4> score(const GPT& model, const Pair& correct, const Pair& foreign, std::mt19937& rng,
    bool verify_cpu_loss) {
    auto prompts = std::array{correct.prompt, correct.prompt, correct.prompt, correct.prompt};
    const auto span = [&](Ids& ids) { return std::span(ids).subspan(correct.question_begin, correct.question_size()); };
    std::ranges::copy(std::span(foreign.prompt).subspan(foreign.question_begin, foreign.question_size()),
        span(prompts[1]).begin());
    std::ranges::fill(span(prompts[2]), std::uint32_t{' '});
    auto shuffled = span(prompts[3]);
    std::shuffle(shuffled.begin(), shuffled.end(), rng);
    if (std::ranges::equal(shuffled, span(prompts[0])))
        std::rotate(shuffled.begin(), shuffled.begin() + 1, shuffled.end());
    require(!std::ranges::equal(shuffled, span(prompts[0])), "Shuffle did not perturb question");
    const auto length = correct.prompt.size() + correct.response.size() - 1;
    Ids inputs, targets;
    inputs.reserve(4 * length); targets.reserve(4 * length);
    for (auto& prompt : prompts) {
        prompt.insert(prompt.end(), correct.response.begin(), correct.response.end());
        auto shifted = shift_tokens(prompt);
        inputs.insert(inputs.end(), shifted.inputs.begin(), shifted.inputs.end());
        targets.insert(targets.end(), shifted.targets.begin(), shifted.targets.end());
    }
    const auto logits = model.forward(inputs, 4, length);
    std::array<double, 4> loss{};
    for (std::size_t i = 0; i < loss.size(); ++i) {
        std::vector<std::uint8_t> mask(inputs.size(), 0);
        std::fill_n(mask.begin() + i * length + correct.prompt.size() - 1, correct.response.size(), std::uint8_t{1});
        loss[i] = cross_entropy(logits, targets, mask);
    }
    if (verify_cpu_loss) {
        double independent = 0;
        const auto values = logits.data();
        for (std::size_t p = correct.prompt.size() - 1; p < length; ++p) {
            const auto row = values.subspan(p * model.vocab_size(), model.vocab_size());
            const double max = *std::max_element(row.begin(), row.end());
            double exp_sum = 0;
            for (const auto x : row) exp_sum += std::exp(x - max);
            independent += std::log(exp_sum) + max - row[targets[p]];
        }
        const auto difference = std::abs(independent / correct.response.size() - loss[0]);
        require(difference < 1e-5, "Independent CPU CE differs from backend CE");
        std::cout << "FIRST_EXAMPLE_CPU_CE_DIFF " << difference << '\n';
    }
    return loss;
}

struct Example {
    const Pair* correct;
    const Pair* foreign;
    std::array<double, 4> loss;
};

void summarize(std::vector<Example>& examples) {
    require(!examples.empty(), "No scored conversations");
    const auto n = static_cast<double>(examples.size());
    std::array<double, 4> macro{}, weighted{};
    std::size_t tokens = 0;
    for (const auto& e : examples) {
        const auto count = e.correct->response.size();
        tokens += count;
        for (std::size_t i = 0; i < macro.size(); ++i) {
            macro[i] += e.loss[i];
            weighted[i] += e.loss[i] * count;
        }
    }
    for (std::size_t i = 0; i < macro.size(); ++i) {
        macro[i] /= n; weighted[i] /= tokens;
        std::cout << "LOSS " << scenario[i] << " macro=" << macro[i] << " macro_ppl=" << std::exp(macro[i])
            << " token_weighted=" << weighted[i] << " token_ppl=" << std::exp(weighted[i]) << " tokens=" << tokens << '\n';
        if (i == 0) continue;
        std::vector<double> delta;
        for (const auto& e : examples) delta.push_back(e.loss[i] - e.loss[0]);
        std::sort(delta.begin(), delta.end());
        const auto median = (delta[(delta.size() - 1) / 2] + delta[delta.size() / 2]) / 2;
        const auto mean = macro[i] - macro[0];
        double sum_sq = 0;
        for (double d : delta) sum_sq += (d - mean) * (d - mean);
        std::cout << "PAIRED " << scenario[i] << " minus_correct=" << mean << " relative_percent=" << 100 * mean / macro[0]
            << " median=" << median;
        if (delta.size() > 1) {
            const auto sd = std::sqrt(sum_sq / (n - 1));
            const auto halfwidth = 1.96 * sd / std::sqrt(n);
            std::cout << " sd=" << sd << " ci95_low=" << mean - halfwidth << " ci95_high=" << mean + halfwidth;
        } else std::cout << " sd=NA ci95_low=NA ci95_high=NA";
        std::cout << " correct_wins_percent=" << 100 * std::ranges::count_if(delta, [](auto d) { return d > 0; }) / n << '\n';
    }
    const auto diff = [](const Example& e) { return e.loss[1] - e.loss[0]; };
    std::ranges::sort(examples, {}, diff);
    const auto show = [&](std::string_view label, const Example& e) {
        std::cout << "EXAMPLE " << label << " id=" << e.correct->chat->id << " delta=" << diff(e)
            << " q=" << std::quoted(snippet(e.correct->question)) << " foreign=" << std::quoted(snippet(e.foreign->question))
            << " a=" << std::quoted(snippet(e.correct->answer)) << '\n';
    };
    show("largest_context_gain", examples.back());
    show("lowest_context_gain", examples.front());
    show("closest_to_tie", *std::ranges::min_element(examples, {}, [&](const auto& e) { return std::abs(diff(e)); }));
}

std::string lower_ascii(std::string text) {
    for (char& c : text) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
    return text;
}
bool has(std::string_view text, std::initializer_list<std::string_view> cues) {
    return std::ranges::any_of(cues, [&](auto cue) { return text.find(cue) != text.npos; });
}

void length_stats(std::string_view name, std::vector<std::size_t>& lengths) {
    require(!lengths.empty(), "Empty token length series");
    std::sort(lengths.begin(), lengths.end());
    const auto n = lengths.size();
    const auto at = [&](std::size_t p) { return lengths[(n * p + 99) / 100 - 1]; };
    const auto sum = std::accumulate(lengths.begin(), lengths.end(), std::size_t{0});
    std::cout << "LENGTH " << name << " n=" << n << " tokens=" << sum << " mean=" << double(sum) / n
        << " p50=" << at(50) << " p90=" << at(90) << " p95=" << at(95) << " p99=" << at(99)
        << " max=" << lengths.back() << " over256=" << lengths.end() - std::upper_bound(lengths.begin(), lengths.end(), 256)
        << " over1024=" << lengths.end() - std::upper_bound(lengths.begin(), lengths.end(), 1024) << '\n';
}

void audit_dataset(const ConversationDataset& data, const BPETokenizer& bpe) {
    std::vector<std::size_t> user_lengths, assistant_lengths, whole_lengths;
    std::map<std::string, std::size_t> cues, categories;
    for (const auto& [source, count] : data.alia.sources) std::cout << "SOURCE " << source << ' ' << count << '\n';
    std::map<std::string, std::pair<std::string_view, std::string_view>> samples;
    const auto newline_size = bpe.encode_text("\n").size();
    for (const auto* split : {&data.training, &data.validation, &data.test}) {
        for (const auto& c : *split) {
            const auto encoded = encode_conversation(bpe, c).ids;
            whole_lengths.push_back(encoded.size());
            std::string prompts;
            const Message *first_user = nullptr, *first_assistant = nullptr;
            std::size_t rounds = 0;
            std::size_t offset = 0;
            bool long_query = false;
            for (const auto& msg : c.messages) {
                const auto start = encoded.begin() + offset + 1;
                const auto stop = std::find(start, encoded.end(), BPETokenizer::eot_id);
                require(stop != encoded.end(), "Missing EOT in dataset profile");
                const auto body_size = static_cast<std::size_t>(stop - start);
                offset = static_cast<std::size_t>(stop - encoded.begin()) + 1 + newline_size;
                if (msg.role == MessageRole::user) {
                    user_lengths.push_back(body_size);
                    long_query |= body_size > 256;
                    prompts += ' ' + lower_ascii(msg.content) + ' ';
                    if (!first_user) first_user = &msg;
                } else if (msg.role == MessageRole::assistant) {
                    const auto& t = msg.content;
                    const auto lower = lower_ascii(t);
                    assistant_lengths.push_back(body_size);
                    const bool code = has(t, {"```", "~~~"});
                    cues["fenced_code"] += code;
                    cues["markdown"] += code || has(t, {"**", "\n# ", "\n- ", "\n1. ", "]("}) || t.starts_with("- ");
                    cues["latex"] += has(t, {"\\(", "\\[", "$$", "\\frac", "\\sqrt", "\\begin{"});
                    cues["formula_or_digits"] += t.find_first_of("0123456789") != t.npos;
                    cues["formulaic_opener"] += lower.starts_with("¡claro") || lower.starts_with("claro") ||
                        lower.starts_with("por supuesto") || lower.starts_with("a continuación");
                    cues["english_cues_no_fenced_code"] += !code &&
                        (has(lower, {" the ", " this ", " your "}) && has(lower, {" and ", " with ", " you "}) &&
                         has(lower, {" should ", " are ", " is ", " can "}));
                    if (!first_assistant) first_assistant = &msg;
                    ++rounds;
                } else ++cues["system_messages"];
            }
            cues["single_pair"] += rounds == 1;
            cues["multiple_pairs"] += rounds > 1;
            require(offset + 1 == encoded.size() && encoded[offset] == BPETokenizer::end_id, "Missing dialogue END");
            cues["long_prompt_over256"] += long_query;
            const std::array signals{
                std::pair{"cotidiana", has(prompts, {"comida", "comprar", "cena", "mascota", "dormir", "cocina", "viaje"})},
                std::pair{"saludos", has(prompts, {" hola ", "buenos días", "buenas tardes", "mucho gusto", "preséntate"})},
                std::pair{"cultura_general", has(prompts, {"¿qué es", "¿quién", "¿cuál es", "¿dónde", "¿cuándo"})},
                std::pair{"ciencias", has(prompts, {"molécula", "planeta", "célula", "reacción", "neuron", "gravedad", "especie"})},
                std::pair{"matematicas", has(prompts, {"ecuación", "fracción", "triángulo", "porcentaje", "geometría", "\\frac"})},
                std::pair{"programacion", has(prompts, {"python", "javascript", "script", "programación", "código", "algoritmo"})},
                std::pair{"historia", has(prompts, {"revolución", "siglo", "imperio", "guerra", "histórica", "prehistoria"})},
                std::pair{"razonamiento", has(prompts, {"razona", "paso a paso", "justifica", "deduce", "lógica", "acertijo"})},
                std::pair{"instrucciones", has(prompts, {"debes", "requisito", "formato", "como máximo", "escribe", "lista de"})},
                std::pair{"creativa", has(prompts, {"cuento", "poema", "ficción", "inventa", "personaje", "novela", "canción"})},
                std::pair{"personales", has(prompts, {"me siento", "mi pareja", "mi familia", "amistad", "triste", "me preocupa"})},
                std::pair{"humor", has(prompts, {"chiste", "broma", "sarcas", "humor", "parodia"})}
            };
            bool any = false;
            for (const auto& [category, matches] : signals) if (matches) {
                any = true;
                ++categories[category];
                if (split == &data.validation && first_user && first_assistant &&
                    first_user->content.size() < 380 && first_assistant->content.size() < 650)
                    samples.try_emplace(category, first_user->content, first_assistant->content);
            }
            categories["otros"] += !any;
        }
    }
    length_stats("user_body", user_lengths); length_stats("assistant_body", assistant_lengths);
    length_stats("conversation", whole_lengths);
    for (const auto& [name, count] : cues) std::cout << "CUE " << name << ' ' << count << '\n';
    for (const auto& [category, count] : categories) std::cout << "TOPIC " << category << ' ' << count << '\n';
    for (const auto& [name, texts] : samples) std::cout << "TOPIC_EXAMPLE " << name << " q="
        << std::quoted(snippet(texts.first)) << " a=" << std::quoted(snippet(texts.second)) << '\n' << std::flush;
}
}

int main(int argc, char** argv) try {
    auto args = cli::collect_arguments(argc, argv);
    cli::validate(args, {"--dataset-stats"}, {"--model", "--state", "--output", "--samples", "--seed", "--engine"});
    const auto model_path = cli::required(args, "--model");
    const auto output = cli::required(args, "--output");
    cli::require_output_file(output, false);
    const auto state = load_training_state(cli::value(args, "--state", model_path + ".data"));
    const auto& meta = state.configuration;
    require(meta.at("template") == conversation_template, "Checkpoint does not use mini-gpt-chat-v1");
    require(file_fingerprint(model_path) == meta.at("model_fingerprint") &&
        file_fingerprint(state.tokenizer_path) == meta.at("tokenizer_fingerprint"), "Checkpoint or tokenizer fingerprint differs");
    cli::Arguments dataset_args{"dataset"};
    restore_configuration_arguments(dataset_args, meta);
    const auto input = dataset_input(dataset_args, state.corpus_path);
    require(input.conversational, "Expected a conversational checkpoint");
    const auto dataset = load_conversation_dataset(input.options);
    require(dataset.fingerprint == meta.at("dataset_fingerprint"), "Dataset fingerprint differs from training");
    print_dataset_stats(std::cout, dataset);
    const auto tokenizer = BPETokenizer::load(state.tokenizer_path);
    const auto model = GPT::load(model_path);
    require(model.vocab_size() == tokenizer.vocab_size(), "Tokenizer vocabulary differs from model");
    const auto engine = cli::value(args, "--engine", "fp32");
    require(engine == "fp32" || engine == "reference", "Use --engine fp32 or reference");
#ifdef MINI_GPT_ENABLE_CUDA
    cuda::set_engine(engine == "reference" ? cuda::Engine::reference : cuda::Engine::fp32);
#endif
    const auto context = std::min(model.max_seq_len(), cli::size_value(dataset_args, "--context-length", model.max_seq_len()));
    std::cout << "MODEL params=" << model.parameter_count().total() << " context=" << context << " vocab=" << model.vocab_size()
        << " dim=" << model.embedding_dim() << " heads=" << model.num_heads() << " layers=" << model.num_layers()
        << " mlp=" << model.mlp_hidden_dim() << " optimizer_step=" << meta.at("optimizer_step") << '\n';
    std::vector<Pair> pairs;
    for (const auto& chat : dataset.validation) pairs.push_back(first_pair(tokenizer, chat));
    std::map<std::size_t, std::vector<std::size_t>> matches;
    for (std::size_t i = 0; i < pairs.size(); ++i) matches[pairs[i].question_size()].push_back(i);
    std::mt19937 rng(static_cast<std::uint32_t>(cli::size_value(args, "--seed", 42, 0)));
    std::vector<std::pair<std::size_t, std::size_t>> candidates;
    std::size_t too_long = 0, unchanged = 0, unmatched = 0;
    for (std::size_t i = 0; i < pairs.size(); ++i) {
        const auto& p = pairs[i];
        if (p.prompt.size() + p.response.size() - 1 > context) { ++too_long; continue; }
        const auto body = std::span(p.prompt).subspan(p.question_begin, p.question_size());
        if (std::ranges::all_of(body, [&](auto id) { return id == body.front(); })) { ++unchanged; continue; }
        std::vector<std::size_t> same_length;
        for (auto other : matches.at(p.question_size())) {
            if (i != other && (p.chat->group_id.empty() || p.chat->group_id != pairs[other].chat->group_id)) {
                const auto& q = pairs[other];
                if (!std::ranges::equal(body, std::span(q.prompt).subspan(q.question_begin, q.question_size())))
                    same_length.push_back(other);
            }
        }
        if (same_length.empty()) { ++unmatched; continue; }
        std::uniform_int_distribution<std::size_t> choose(0, same_length.size() - 1);
        candidates.emplace_back(i, same_length[choose(rng)]);
    }
    std::shuffle(candidates.begin(), candidates.end(), rng);
    const auto samples = std::min(candidates.size(), cli::size_value(args, "--samples", 512));
    require(samples != 0, "No eligible validation pairs");
    std::cout << "SELECTION validation=" << pairs.size() << " eligible=" << candidates.size() << " used=" << samples
        << " over_context=" << too_long << " unchanged=" << unchanged << " no_length_match=" << unmatched << '\n';
    const auto& example = pairs[candidates.front().first];
    print_ids("PROMPT_IDS", example.prompt); print_ids("RESPONSE_BODY_IDS", example.response);
    std::cout << "TRAIN_AND_CHAT_PREFIX\n" << tokenizer.decode(example.prompt) << '\n';
    const auto& shorter = *std::ranges::min_element(pairs, {}, [](const auto& pair) {
        return pair.prompt.size() + pair.response.size();
    });
    auto serialized = shorter.prompt;
    serialized.insert(serialized.end(), shorter.response.begin(), shorter.response.end());
    serialized.push_back(BPETokenizer::eot_id);
    const auto newline = tokenizer.encode_text("\n");
    serialized.insert(serialized.end(), newline.begin(), newline.end());
    serialized.push_back(BPETokenizer::end_id);
    std::cout << "SHORT_TRAIN_AND_CHAT_PREFIX\n" << tokenizer.decode(shorter.prompt) << '\n';
    print_ids("SHORT_PREFIX_IDS", shorter.prompt);
    std::cout << "SHORT_COMPLETE_PAIR\n" << tokenizer.decode(serialized) << '\n';
    print_ids("SHORT_PAIR_IDS", serialized);
    std::ofstream csv(output, std::ios::binary);
    require(bool(csv), "Cannot open CSV output");
    csv << "id,foreign_id,prompt_tokens,question_tokens,response_tokens,correct,foreign,empty_semantics,shuffled,question,foreign_question,response\n"
        << std::setprecision(10);
    std::vector<Example> examples;
    std::cout << std::setprecision(9) << std::flush;
    for (std::size_t i = 0; i < samples; ++i) {
        const auto [a, b] = candidates[i];
        const auto& p = pairs[a]; const auto& q = pairs[b];
        const auto loss = score(model, p, q, rng, i == 0);
        examples.push_back({&p, &q, loss});
        csv << csv_field(p.chat->id) << ',' << csv_field(q.chat->id) << ',' << p.prompt.size() << ','
            << p.question_size() << ',' << p.response.size();
        for (double v : loss) csv << ',' << v;
        csv << ',' << csv_field(p.question) << ',' << csv_field(q.question) << ',' << csv_field(p.answer) << '\n';
        if ((i + 1) % 64 == 0) std::cout << "SCORED " << i + 1 << '/' << samples << '\n' << std::flush;
    }
    csv.close();
    require(bool(csv), "Writing the CSV failed");
    summarize(examples);
    std::cout << std::flush;
    if (cli::has(args, "--dataset-stats")) audit_dataset(dataset, tokenizer);
    return 0;
} catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << '\n';
    return 1;
}
