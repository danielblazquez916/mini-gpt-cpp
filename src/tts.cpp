#include "mini_gpt/tts.hpp"
#include "mini_gpt/data_loader.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace mini_gpt::speech {
namespace {
constexpr auto javier_voice_id = "b8623413606443d5b15cdb4c35ad3c9a";

std::string_view strip(std::string_view value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    return first == value.npos ? std::string_view{} :
        value.substr(first, value.find_last_not_of(" \t\r\n") - first + 1);
}

std::string json_string(std::string_view value) {
    constexpr char hex[] = "0123456789abcdef";
    std::string result = "\"";
    for (unsigned char ch : value) {
        if (ch == '"' || ch == '\\') result += '\\';
        if (ch < 32) {
            result += "\\u00";
            result += hex[ch >> 4];
            result += hex[ch & 15];
        } else result += static_cast<char>(ch);
    }
    return result + '"';
}

class Fish final : public Provider {
public:
    Fish(std::unique_ptr<HttpTransport> transport, std::string key, std::string voice, std::string model,
        std::string manual_tag)
        : transport_(std::move(transport)), authorization_("Bearer " + key),
          voice_(voice.empty() ? javier_voice_id : std::move(voice)), model_(std::move(model)),
          manual_tag_(std::move(manual_tag)) {
        if (!transport_) throw std::invalid_argument("Fish Audio needs an HTTP transport");
        if (key.empty() || !std::ranges::all_of(key, [](unsigned char c) { return c >= 33 && c <= 126; }))
            throw std::invalid_argument("FISH_AUDIO_API_KEY en .env tiene un formato no válido.");
        if (model_ != "s2.1-pro-free" && model_ != "s2.1-pro" && model_ != "s2-pro" && model_ != "drama-3")
            throw std::invalid_argument("Modelo Fish Audio no admitido por esta integración.");
        if (!manual_tag_.empty()) validate_fish_tag(manual_tag_);
    }

    void synthesize(std::string_view text, bool streaming, const ReceiveAudio& receive) override {
        const std::array<HttpHeader, 3> headers{{
            {"Authorization", authorization_}, {"Content-Type", "application/json"}, {"model", model_}}};
        std::string script;
        if (!manual_tag_.empty()) {
            script = manual_tag_;
            script += ' ';
            script += text;
            text = script;
        }
        const auto data = "{\"text\":" + json_string(text) + ",\"reference_id\":" + json_string(voice_) +
            ",\"format\":\"pcm\",\"sample_rate\":" + std::to_string(pcm_sample_rate) +
            ",\"latency\":" + json_string(streaming ? "balanced" : "normal") + "}";
        transport_->post_json("/v1/tts", headers, data, [](unsigned status, std::string_view type) {
            if (status != 200) throw std::runtime_error("Fish Audio HTTP " + std::to_string(status));
            const auto mime = type.substr(0, type.find(';'));
            if (mime != "audio/pcm" && mime != "audio/x-pcm" && mime != "application/octet-stream")
                throw std::runtime_error("Fish Audio devolvió un tipo de audio inesperado.");
        }, receive);
    }
private:
    std::unique_ptr<HttpTransport> transport_;
    std::string authorization_, voice_, model_, manual_tag_;
};
}

void validate_fish_tag(std::string_view tag) {
    if (!tag.starts_with('[') || !tag.ends_with(']') || tag.size() < 3)
        throw std::invalid_argument("--fish-tag requiere una indicación entre corchetes, por ejemplo [crying].");
    const auto direction = tag.substr(1, tag.size() - 2);
    if (strip(direction).empty() || direction.find_first_of("[]") != direction.npos ||
        std::ranges::any_of(direction, [](unsigned char ch) { return ch < 32 || ch == 127; }))
        throw std::invalid_argument("--fish-tag requiere una sola indicación no vacía entre corchetes.");
    static_cast<void>(utf8_codepoint_count(direction));
}

std::filesystem::path fish_project_dotenv(const std::filesystem::path& executable) {
    std::error_code error;
    if (!executable.is_absolute())
        throw std::runtime_error("No se pudo determinar la ubicación del ejecutable para Fish Audio.");
    const auto resolved = std::filesystem::canonical(executable, error);
    if (error) throw std::runtime_error("No se pudo resolver la ubicación del ejecutable para Fish Audio.");

    auto directory = resolved.parent_path();
    while (!directory.empty()) {
        if (std::filesystem::is_regular_file(directory / "CMakeLists.txt", error) &&
            std::filesystem::is_regular_file(directory / "include" / "mini_gpt" / "gpt.hpp", error))
            return directory / ".env";

        auto parent = directory.parent_path();
        if (parent == directory) break;
        directory = std::move(parent);
    }
    throw std::runtime_error("No se encontró la raíz de Mini GPT desde el ejecutable para Fish Audio.");
}

std::string read_fish_api_key(const std::filesystem::path& dotenv) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(std::filesystem::symlink_status(dotenv, error)))
        throw std::runtime_error("No se pudo abrir .env en la raíz del proyecto para Fish Audio.");
    std::ifstream input(dotenv, std::ios::binary);
    if (!input) throw std::runtime_error("No se pudo abrir .env en la raíz del proyecto para Fish Audio.");
    std::string key;
    bool first_line = true;
    for (std::string storage; std::getline(input, storage);) {
        std::string_view line = storage;
        if (first_line && line.starts_with("\xef\xbb\xbf")) line.remove_prefix(3);
        first_line = false;
        line = strip(line);
        if (line.starts_with("export ") || line.starts_with("export\t")) line = strip(line.substr(7));
        const auto equals = line.find('=');
        if (equals == line.npos || strip(line.substr(0, equals)) != "FISH_AUDIO_API_KEY") continue;

        auto value = strip(line.substr(equals + 1));
        if (value.starts_with('"') || value.starts_with('\'')) {
            const auto end = value.find(value.front(), 1);
            const auto suffix = end == value.npos ? std::string_view{} : strip(value.substr(end + 1));
            if (end == value.npos || (!suffix.empty() && !suffix.starts_with('#')))
                throw std::runtime_error("FISH_AUDIO_API_KEY tiene comillas incorrectas en .env.");
            value = value.substr(1, end - 1);
        } else {
            const auto comment = value.find('#');
            if (comment == 0 || (comment != value.npos && (value[comment - 1] == ' ' || value[comment - 1] == '\t')))
                value = strip(value.substr(0, comment));
        }
        key = value;
    }
    if (input.bad()) throw std::runtime_error("No se pudo leer .env para configurar Fish Audio.");
    if (key.empty()) throw std::runtime_error("Falta FISH_AUDIO_API_KEY en .env de la raíz del proyecto.");
    return key;
}

std::string prepare_text(std::string_view original) {
    static_cast<void>(utf8_codepoint_count(original));
    std::string result;
    std::string_view fence;
    std::size_t i = 0;
    bool new_line = true;
    while (i < original.size()) {
        const auto rest = original.substr(i);
        if (new_line) {
            const auto line = strip(rest.substr(0, rest.find('\n')));
            if (line.starts_with("```") || line.starts_with("~~~") || !fence.empty()) {
                if (fence.empty()) { fence = line.substr(0, 3); result += " Incluye un bloque de código. "; }
                else if (line.starts_with(fence)) fence = {};
                const auto nl = rest.find('\n');
                if (nl == rest.npos) break;
                i += nl + 1;
                continue;
            }
        }
        if (rest.starts_with("<|") && rest.find("|>") != rest.npos) {
            i += rest.find("|>") + 2;
            continue;
        }
        if (rest.starts_with("<think>")) {
            const auto end = rest.find("</think>");
            if (end == rest.npos) break;
            i += end + 8;
            continue;
        }
        std::string_view close;
        std::size_t opening = 2;
        if (rest.starts_with("$$")) close = "$$";
        else if (rest.starts_with("\\[")) close = "\\]";
        else if (rest.starts_with("\\(")) close = "\\)";
        else if (rest.starts_with('$')) { close = "$"; opening = 1; }
        if (!close.empty()) {
            const auto end = rest.find(close, opening);
            if (end != rest.npos && (opening == 2 || rest.substr(opening, end - opening).find_first_of("=^_\\") != rest.npos)) {
                result += " una expresión matemática ";
                i += end + close.size();
                continue;
            }
        }
        if (rest.starts_with("](")) {
            const auto end = rest.find(')', 2);
            if (end != rest.npos) { i += end + 1; continue; }
        }
        const auto ch = static_cast<unsigned char>(rest.front());
        if (std::isspace(ch)) {
            if (!result.empty() && result.back() != ' ') result += ' ';
        } else if (ch != '`' && ch != '*' && ch != '[' && ch != ']' && !(new_line && (ch == '#' || ch == '-'))) {
            result += static_cast<char>(ch);
        }
        new_line = ch == '\n' || (new_line && std::isspace(ch));
        ++i;
    }
    return std::string(strip(result));
}

std::unique_ptr<Provider> fish_provider(std::unique_ptr<HttpTransport> transport, std::string api_key,
    std::string voice_id, std::string model, std::string manual_tag) {
    return std::make_unique<Fish>(std::move(transport), std::move(api_key), std::move(voice_id), std::move(model),
        std::move(manual_tag));
}

Timing speak(Provider* provider, PcmOutput* output, std::string_view original, bool streaming) {
    if (!provider) return {};
    using Clock = std::chrono::steady_clock;
    using Ms = std::chrono::duration<double, std::milli>;
    const auto start = Clock::now();
    const auto text = prepare_text(original);
    if (text.empty()) return {};
    if (!output) throw std::invalid_argument("No hay salida PCM.");
    Timing timing;
    std::vector<std::uint8_t> buffer;
    std::size_t total = 0;
    constexpr std::size_t max_audio = 64 * 1024 * 1024, stream_block = 4096;
    const auto play = [&] {
        const auto ready = buffer.size() & ~std::size_t{1};
        if (!ready) return;
        output->enqueue(std::span(buffer).first(ready));
        if (!timing.spoken) timing.playback_start_ms = Ms(Clock::now() - start).count();
        timing.spoken = true;
        if (ready == buffer.size()) buffer.clear();
        else { buffer.front() = buffer.back(); buffer.resize(1); }
    };
    const auto request = Clock::now();
    provider->synthesize(text, streaming, [&](AudioChunk chunk) {
        if (chunk.empty()) return;
        if (total == 0) timing.first_audio_ms = Ms(Clock::now() - request).count();
        if (chunk.size() > max_audio - total) throw std::runtime_error("Audio de respuesta demasiado grande.");
        total += chunk.size();
        buffer.insert(buffer.end(), chunk.begin(), chunk.end());
        if (streaming && buffer.size() >= stream_block) play();
    });
    timing.synthesis_ms = Ms(Clock::now() - request).count();
    if (!total || total % 2) throw std::runtime_error("Fish Audio devolvió PCM vacío o incompleto.");
    play();
    output->finish();
    timing.total_ms = Ms(Clock::now() - start).count();
    return timing;
}

} // namespace mini_gpt::speech
