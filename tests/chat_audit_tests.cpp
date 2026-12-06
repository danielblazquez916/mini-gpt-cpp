#include "mini_gpt/conversation.hpp"
#include "mini_gpt/cross_entropy.hpp"
#include "mini_gpt/training_batch.hpp"
#include "mini_gpt/tts.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
using namespace mini_gpt;
namespace voice = mini_gpt::speech;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class F>
void rejects(F action) {
    try { action(); } catch (const std::exception&) { return; }
    throw std::runtime_error("Expected rejection");
}

void template_and_masks() {
    BPETokenizer bpe(260);
    const Conversation dialogue{"manual", {{MessageRole::user, "A"}, {MessageRole::assistant, "B"},
        {MessageRole::user, "C"}, {MessageRole::assistant, "D"}}};
    const auto full = encode_conversation(bpe, dialogue);
    const auto masked = encode_conversation(bpe, dialogue, true);
    const std::vector<std::uint32_t> golden{256, 32, 65, 32, 258, 10, 257, 32, 66, 32, 258, 10,
        256, 32, 67, 32, 258, 10, 257, 32, 68, 32, 258, 10, 259};
    const std::vector<std::uint8_t> expected_mask{0,0,0,0,0,0,0,1,1,1,1,0,0,0,0,0,0,0,0,1,1,1,1,0,1};
    check(full.ids == golden && masked.ids == golden && masked.supervision == expected_mask,
        "Exact manual conversation and assistant-only mask");
    check(std::ranges::all_of(full.supervision, [](auto byte) { return byte == 1; }), "Full autoregressive mask");
    auto prompt = encode_chat_turn(bpe, "A");
    check(prompt.size() == 7 && std::ranges::equal(prompt, std::span(golden).first(7)), "First chat prefix");
    check(encode_assistant_body(bpe, "B") == std::vector<std::uint32_t>{32, 66, 32}, "Assistant-body spaces");
    append_generated_chat_turn(bpe, prompt, std::span(golden).subspan(7, 4));
    auto next = encode_chat_turn(bpe, "C");
    prompt.insert(prompt.end(), next.begin(), next.end());
    const auto history = encode_chat_prefix(bpe, std::span(dialogue.messages).first(3));
    check(prompt == history && std::ranges::equal(history, std::span(golden).first(19)), "Multi-turn IDs");
    check(bpe.decode(prompt) == "<|user|> A <|eot|>\n<|assistant|> B <|eot|>\n<|user|> C <|eot|>\n<|assistant|>",
        "Multi-turn serialization");
    append_generated_chat_turn(bpe, prompt, std::array<std::uint32_t, 1>{BPETokenizer::end_id});
    check(prompt.empty(), "END resets conversation");

    TextDataLoader windows({full}, {}, 6, 1, 42, false);
    const auto first = *windows.next_batch();
    const auto second = *windows.next_batch();
    check(first.targets == std::vector<std::uint32_t>{32,65,32,258,10,257} &&
        second.inputs == std::vector<std::uint32_t>{32,258,10,257,32,66} &&
        second.targets == std::vector<std::uint32_t>{258,10,257,32,66,32} &&
        second.mask == std::vector<std::uint8_t>{0,0,0,1,1,1}, "Manual target shift and overlapping context");

    const TokenizedConversation a{{256, 65, 258, 257, 66, 258, 259}, {1,1,1,1,1,1,1}};
    const TokenizedConversation b{{256, 67, 258, 257, 68, 258, 259}, {1,1,1,1,1,1,1}};
    TextDataLoader loader({a, b}, {}, 12, 2, 42, false);
    const auto padded = *loader.next_batch();
    check(padded.mask[5] == 1 && padded.mask[6] == 0 && padded.targets[5] == 259, "Padding and END");
    const auto packed = arrange_batch(padded, BatchLayout::packed);
    check(packed.batch_size == 1 && packed.segment_starts == std::vector<std::uint32_t>{0,0,0,0,0,0,6,6,6,6,6,6} &&
        packed.targets == std::vector<std::uint32_t>{65,258,257,66,258,259,67,258,257,68,258,259},
        "Packing must not predict the following dialogue");
    const Tensor logits({1,3,2}, {0, 0, 0, std::log(3.0F), 80, -80});
    const auto ce = cross_entropy(logits, std::array<std::uint32_t,3>{0,1,0}, std::array<std::uint8_t,3>{1,1,0});
    check(std::abs(ce - (std::log(2.0) + std::log(4.0 / 3)) / 2) < 1e-6, "Manual masked CE");
}

struct MockOutput : voice::PcmOutput {
    std::vector<std::uint8_t> bytes;
    bool finished = false;
    void enqueue(voice::AudioChunk chunk) override {
        check(chunk.size() % 2 == 0, "PCM samples must remain whole");
        bytes.insert(bytes.end(), chunk.begin(), chunk.end());
    }
    void finish() override { finished = true; }
};

struct MockHttp : voice::HttpTransport {
    std::size_t calls = 0;
    unsigned status = 200;
    std::string mime = "audio/pcm";
    std::string expected_model = "s2.1-pro-free";
    std::string payload;
    std::vector<std::uint8_t> data = std::vector<std::uint8_t>(4100);
    std::function<void()> before_last;
    MockHttp() {
        for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(i % 251);
    }
    void post_json(std::string_view path, std::span<const voice::HttpHeader> headers, std::string_view body,
        const voice::ReceiveHeaders& start, const voice::ReceiveAudio& receive) override {
        ++calls;
        check(path == "/v1/tts" && headers.size() == 3 && headers[0].first == "Authorization" &&
            headers[0].second == "Bearer fake-key" && headers[2].first == "model" && headers[2].second == expected_model,
            "Fish HTTP contract");
        payload = body;
        start(status, mime);
        receive(std::span(data).first(4097));
        if (before_last) before_last();
        receive(std::span(data).subspan(4097));
    }
};

void fish_configuration_tests() {
    struct TemporaryFile {
        std::filesystem::path path = std::filesystem::temp_directory_path() /
            ("mini-gpt-fish-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".env");
        ~TemporaryFile() {
            std::error_code error;
            std::filesystem::remove(path, error);
        }
        void write(std::string_view contents) const {
            std::ofstream out(path, std::ios::binary);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out << contents;
            out.close();
        }
    } file;
    const auto check_key_error = [&](std::string_view expected) {
        try {
            static_cast<void>(voice::read_fish_api_key(file.path));
        } catch (const std::runtime_error& error) {
            check(error.what() == expected, "Fish key errors describe the problem without echoing file contents");
            return;
        }
        throw std::runtime_error("Expected a Fish key configuration error");
    };
    check_key_error("No se pudo abrir .env en la raíz del proyecto para Fish Audio.");
    file.write("\xef\xbb\xbf" "export FISH_AUDIO_API_KEY = \"fake-key\" # comment\r\n"
        "# FISH_AUDIO_API_KEY=unused\r\nUNRELATED=ignored\r\n");
    check(voice::read_fish_api_key(file.path) == "fake-key", "Fish key from dotenv with BOM, CRLF and quotes");
    file.write("FISH_AUDIO_API_KEY='old-key'\nFISH_AUDIO_API_KEY=fake-key # final value\n");
    check(voice::read_fish_api_key(file.path) == "fake-key", "Last dotenv assignment wins");
    file.write("FISH_AUDIO_API_KEY='unclosed\n");
    check_key_error("FISH_AUDIO_API_KEY tiene comillas incorrectas en .env.");
    file.write("FISH_AUDIO_API_KEY= # empty\n");
    check_key_error("Falta FISH_AUDIO_API_KEY en .env de la raíz del proyecto.");

    auto owned = std::make_unique<MockHttp>();
    auto* http = owned.get();
    auto provider = voice::fish_provider(std::move(owned), "fake-key", {}, "s2.1-pro-free");
    provider->synthesize("Hola", false, [](voice::AudioChunk) {});
    check(http->payload.find("\"reference_id\":\"b8623413606443d5b15cdb4c35ad3c9a\"") != http->payload.npos,
        "Fish defaults to Javier when voice is omitted");
}

void fish_dotenv_location_tests() {
    namespace fs = std::filesystem;
    struct Fixture {
        fs::path directory = fs::temp_directory_path() /
            ("mini-gpt-fish-root-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        Fixture() { check(fs::create_directory(directory), "Create private Fish path fixture"); }
        ~Fixture() {
            std::error_code error;
            fs::remove_all(directory, error);
        }
        void write(const fs::path& relative, std::string_view contents = {}) const {
            const auto file = directory / relative;
            fs::create_directories(file.parent_path());
            std::ofstream out(file, std::ios::binary);
            out.exceptions(std::ios::badbit | std::ios::failbit);
            out << contents;
            out.close();
        }
    } fixture;

    const auto executable = fs::path("build") / "Release" / "gpt_chat.exe";
    fixture.write("CMakeLists.txt");
    fixture.write("include/mini_gpt/gpt.hpp");
    fixture.write(".env", "FISH_AUDIO_API_KEY=parent-key\n");
    fixture.write("project/CMakeLists.txt");
    fixture.write("project/include/mini_gpt/gpt.hpp");
    fixture.write("project/.env", "FISH_AUDIO_API_KEY=root-key\n");
    fixture.write("project/build/Release/.env", "FISH_AUDIO_API_KEY=build-key\n");
    fixture.write("project" / executable);

    const auto project = fixture.directory / "project";
    check(voice::read_fish_api_key(voice::fish_project_dotenv(project / executable)) == "root-key",
        "Take the .env of the closest project root, ignoring .env beside the executable");
    const auto relocated = fixture.directory / "relocated project";
    fs::rename(project, relocated);
    const auto dotenv = voice::fish_project_dotenv(relocated / executable);
    check(dotenv == fs::canonical(relocated) / ".env" && voice::read_fish_api_key(dotenv) == "root-key",
        "Resolve credentials after relocating the project and executable together");

    fs::remove(dotenv);
    check(voice::fish_project_dotenv(relocated / executable) == dotenv,
        "A missing project .env must not select an ancestor or build .env");
    rejects([&] { voice::read_fish_api_key(dotenv); });
    std::error_code link_error;
    fs::create_symlink(fixture.directory / ".env", dotenv, link_error);
    if (!link_error) rejects([&] { voice::read_fish_api_key(dotenv); });
    rejects([&] { voice::fish_project_dotenv(executable); });
}

void fish_tag_tests() {
    const auto check_script = [](std::string model, std::string tag, std::string_view original, std::string_view expected) {
        auto owned = std::make_unique<MockHttp>();
        auto* http = owned.get();
        http->expected_model = model;
        auto provider = voice::fish_provider(std::move(owned), "fake-key", "fixture-voice", std::move(model), std::move(tag));
        MockOutput output;
        check(!voice::speak(provider.get(), &output, "<|eot|>", false).spoken && http->calls == 0,
            "A direction alone must not trigger synthesis");
        check(voice::speak(provider.get(), &output, original, false).spoken && output.finished && http->calls == 1,
            "Fish sends one request with directions and plays the result");
        check(http->payload.starts_with("{\"text\":\"" + std::string(expected) + "\","), "Speech text must match exactly");
    };
    check_script("drama-3", {}, "¡Felicidades!", "¡Felicidades!");
    for (const auto* model : {"s2.1-pro-free", "s2.1-pro", "s2-pro"}) check_script(model, {}, "Hola.", "Hola.");
    check_script("drama-3", "[crying]", "**Hoy ha sido un día complicado.**",
        "[crying] Hoy ha sido un día complicado.");
    check_script("drama-3", "[con calma y énfasis]", "¿Vienes mañana?", "[con calma y énfasis] ¿Vienes mañana?");
    check_script("s2-pro", "[con calma y énfasis]", "Ya llegamos.", "[con calma y énfasis] Ya llegamos.");
    for (const auto* tag : {"[crying]", "[crazy]", "[laughing]", "[angry]", "[whispering]", "[excited]", "[sarcastic]"})
        voice::validate_fish_tag(tag);
    for (const auto* invalid : {"", "crying", "[]", "[ ]", "[a][b]", "[tag\n]"})
        rejects([&] { voice::validate_fish_tag(invalid); });
}

void speech_tests() {
    const std::string original = "<|assistant|> **¡Qué día!** [guía](https://example.invalid/secret) `café` \\(x=2\\).\n"
        "```cpp\nsecret_code\n```\n<|eot|>";
    const auto speech = voice::prepare_text(original);
    check(speech.find("¡Qué día!") != speech.npos && speech.find("guía") != speech.npos &&
        speech.find("café") != speech.npos && speech.find("expresión matemática") != speech.npos &&
        speech.find("secret") == speech.npos && speech.find("<|") == speech.npos, "Normalize speech without changing UTF-8");
    auto owned = std::make_unique<MockHttp>();
    auto* http = owned.get();
    auto provider = voice::fish_provider(std::move(owned), "fake-key", "fixture-voice", "s2.1-pro-free");
    MockOutput streaming, buffered;
    check(!voice::speak(nullptr, &buffered, original, true).spoken && http->calls == 0, "Disabled voice must make no requests");
    check(!voice::speak(provider.get(), &buffered, "<|end|>", false).spoken && http->calls == 0, "Do not send empty text");
    http->before_last = [&] { check(streaming.bytes.size() == 4096, "Streaming starts before the last HTTP chunk"); };
    const auto timing = voice::speak(provider.get(), &streaming, original, true);
    check(timing.spoken && streaming.finished && streaming.bytes == http->data && http->calls == 1 &&
        http->payload.find("\"format\":\"pcm\"") != http->payload.npos &&
        http->payload.find("\"reference_id\":\"fixture-voice\"") != http->payload.npos &&
        http->payload.find("\"sample_rate\":24000") != http->payload.npos &&
        http->payload.find("fake-key") == http->payload.npos, "Stream finished in order and one request");
    http->before_last = [&] { check(buffered.bytes.empty(), "Buffered mode waits for the entire response"); };
    voice::speak(provider.get(), &buffered, original, false);
    check(buffered.bytes == streaming.bytes && buffered.finished && http->calls == 2, "Buffered and streamed audio match");
    http->before_last = {};
    for (unsigned status : {401, 402, 429, 503, 302}) {
        http->status = status;
        rejects([&] { voice::speak(provider.get(), &buffered, original, false); });
    }
    http->status = 200; http->mime = "application/json";
    rejects([&] { voice::speak(provider.get(), &buffered, original, false); });
    http->mime = "audio/pcm"; http->data.pop_back();
    rejects([&] { voice::speak(provider.get(), &buffered, original, false); });
}
}

int main() try {
    template_and_masks();
    fish_configuration_tests();
    fish_dotenv_location_tests();
    fish_tag_tests();
    speech_tests();
    std::cout << "Conversational fixtures and mocked voice tests passed\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
