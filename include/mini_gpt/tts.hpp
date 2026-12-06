#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>

namespace mini_gpt::speech {

inline constexpr unsigned pcm_sample_rate = 24000;
using AudioChunk = std::span<const std::uint8_t>;
using ReceiveAudio = std::function<void(AudioChunk)>;
using HttpHeader = std::pair<std::string_view, std::string_view>;
using ReceiveHeaders = std::function<void(unsigned, std::string_view)>;

class HttpTransport {
public:
    virtual ~HttpTransport() = default;
    virtual void post_json(std::string_view path, std::span<const HttpHeader> headers, std::string_view body,
        const ReceiveHeaders& receive_headers, const ReceiveAudio& receive_audio) = 0;
};

class Provider {
public:
    virtual ~Provider() = default;
    virtual void synthesize(std::string_view text, bool streaming, const ReceiveAudio& receive) = 0;
};

class PcmOutput {
public:
    virtual ~PcmOutput() = default;
    virtual void enqueue(AudioChunk bytes) = 0;
    virtual void finish() = 0;
};

struct Timing {
    double first_audio_ms = 0, synthesis_ms = 0, playback_start_ms = 0, total_ms = 0;
    bool spoken = false;
};

std::string prepare_text(std::string_view original);
std::filesystem::path fish_project_dotenv(const std::filesystem::path& executable);
std::string read_fish_api_key(const std::filesystem::path& dotenv);
void validate_fish_tag(std::string_view tag);
std::unique_ptr<Provider> fish_provider(std::unique_ptr<HttpTransport> transport, std::string api_key,
    std::string voice_id, std::string model, std::string manual_tag = {});
std::unique_ptr<Provider> system_fish_provider(std::string voice_id, std::string model, std::string manual_tag = {});
std::unique_ptr<PcmOutput> system_pcm_output();

// Audio is 24 kHz, 16-bit mono. A null provider leaves the text-only path idle.
Timing speak(Provider* provider, PcmOutput* output, std::string_view original, bool streaming);

} // namespace mini_gpt::speech
