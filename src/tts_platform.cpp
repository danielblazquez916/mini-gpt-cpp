#include "mini_gpt/tts.hpp"

#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <mmsystem.h>
#include <winhttp.h>

#include <array>
#include <deque>
#include <vector>

namespace mini_gpt::speech {
namespace {
struct InternetHandle {
    HINTERNET value = nullptr;
    InternetHandle() = default;
    explicit InternetHandle(HINTERNET handle) : value(handle) {}
    ~InternetHandle() { if (value) WinHttpCloseHandle(value); }
    InternetHandle(const InternetHandle&) = delete;
    InternetHandle& operator=(const InternetHandle&) = delete;
};

void require_http(bool success, const char* step) {
    if (!success) throw std::runtime_error(std::string("Fish Audio ") + step + " (WinHTTP " +
        std::to_string(GetLastError()) + ").");
}
std::wstring ascii(std::string_view value) { return {value.begin(), value.end()}; }

std::filesystem::path executable_path() {
    std::wstring buffer(32768, L'\0');
    const auto length = GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    if (!length || length >= buffer.size())
        throw std::runtime_error("No se pudo determinar la ubicación del ejecutable para Fish Audio.");
    buffer.resize(length);
    return std::filesystem::path(buffer);
}

class WinHttpTransport final : public HttpTransport {
public:
    WinHttpTransport()
        : session_(WinHttpOpen(L"Mini GPT TTS/1", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
              WINHTTP_NO_PROXY_NAME, WINHTTP_NO_PROXY_BYPASS, 0)),
          connection_(session_.value ? WinHttpConnect(session_.value, L"api.fish.audio", INTERNET_DEFAULT_HTTPS_PORT, 0) : nullptr) {
        require_http(connection_.value != nullptr, "no pudo abrir la conexión");
        require_http(WinHttpSetTimeouts(session_.value, 5000, 5000, 10000, 20000) != FALSE, "no pudo fijar timeouts");
    }

    void post_json(std::string_view path, std::span<const HttpHeader> headers, std::string_view body,
        const ReceiveHeaders& on_headers, const ReceiveAudio& on_bytes) override {
        if (body.size() > MAXDWORD) throw std::invalid_argument("Petición de voz demasiado grande.");
        const auto endpoint = ascii(path);
        InternetHandle request(WinHttpOpenRequest(connection_.value, L"POST", endpoint.c_str(), nullptr,
            WINHTTP_NO_REFERER, WINHTTP_DEFAULT_ACCEPT_TYPES, WINHTTP_FLAG_SECURE));
        require_http(request.value != nullptr, "no pudo preparar POST");
        DWORD redirects = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
        require_http(WinHttpSetOption(request.value, WINHTTP_OPTION_REDIRECT_POLICY, &redirects, sizeof redirects) != FALSE,
            "no pudo desactivar redirecciones");
        std::wstring block;
        for (const auto& [name, value] : headers) block += ascii(name) + L": " + ascii(value) + L"\r\n";
        require_http(WinHttpAddRequestHeaders(request.value, block.c_str(), static_cast<DWORD>(block.size()),
            WINHTTP_ADDREQ_FLAG_ADD) != FALSE, "no pudo configurar las cabeceras");
        const auto n = static_cast<DWORD>(body.size());
        require_http(WinHttpSendRequest(request.value, WINHTTP_NO_ADDITIONAL_HEADERS, 0,
            const_cast<char*>(body.data()), n, n, 0) != FALSE, "no pudo enviar la petición");
        require_http(WinHttpReceiveResponse(request.value, nullptr) != FALSE, "no pudo recibir la respuesta");
        DWORD status = 0, size = sizeof status;
        require_http(WinHttpQueryHeaders(request.value, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
            WINHTTP_HEADER_NAME_BY_INDEX, &status, &size, WINHTTP_NO_HEADER_INDEX) != FALSE, "no pudo leer el estado");
        std::array<wchar_t, 256> type{};
        size = static_cast<DWORD>(sizeof type);
        std::string mime;
        if (WinHttpQueryHeaders(request.value, WINHTTP_QUERY_CONTENT_TYPE, WINHTTP_HEADER_NAME_BY_INDEX, type.data(),
            &size, WINHTTP_NO_HEADER_INDEX)) {
            for (auto ch : type) {
                if (!ch) break;
                mime += static_cast<char>(ch >= L'A' && ch <= L'Z' ? ch + (L'a' - L'A') : ch);
            }
        }
        on_headers(status, mime);
        std::array<std::uint8_t, 8192> bytes{};
        for (;;) {
            DWORD read = 0;
            require_http(WinHttpReadData(request.value, bytes.data(), static_cast<DWORD>(bytes.size()), &read) != FALSE,
                "falló al leer el audio");
            if (!read) break;
            on_bytes(std::span(bytes).first(read));
        }
    }
private:
    InternetHandle session_, connection_;
};

class WaveOutput final : public PcmOutput {
public:
    ~WaveOutput() override {
        if (wave_) {
            waveOutReset(wave_);
            for (const auto& block : queue_) waveOutUnprepareHeader(wave_, &block->header, sizeof(WAVEHDR));
            waveOutClose(wave_);
        }
        if (event_) CloseHandle(event_);
    }

    void enqueue(AudioChunk bytes) override {
        if (bytes.empty() || bytes.size() % 2 || bytes.size() > MAXDWORD)
            throw std::runtime_error("Fragmento PCM inválido.");
        open();
        reap();
        while (queue_.size() >= 8) wait_one();
        auto block = std::make_unique<Block>();
        block->bytes.assign(bytes.begin(), bytes.end());
        block->header.lpData = reinterpret_cast<char*>(block->bytes.data());
        block->header.dwBufferLength = static_cast<DWORD>(block->bytes.size());
        queue_.push_back(std::move(block));
        auto& header = queue_.back()->header;
        if (waveOutPrepareHeader(wave_, &header, sizeof header) != MMSYSERR_NOERROR)
            throw std::runtime_error("Windows no pudo preparar el audio.");
        if (waveOutWrite(wave_, &header, sizeof header) != MMSYSERR_NOERROR)
            throw std::runtime_error("Windows no pudo reproducir el audio.");
    }

    void finish() override {
        reap();
        while (!queue_.empty()) wait_one();
    }
private:
    struct Block {
        std::vector<std::uint8_t> bytes;
        WAVEHDR header{};
    };
    HANDLE event_ = nullptr;
    HWAVEOUT wave_ = nullptr;
    std::deque<std::unique_ptr<Block>> queue_;

    void open() {
        if (wave_) return;
        event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
        if (!event_) throw std::runtime_error("No se pudo crear el evento de audio.");
        WAVEFORMATEX format{};
        format.wFormatTag = WAVE_FORMAT_PCM;
        format.nChannels = 1;
        format.nSamplesPerSec = pcm_sample_rate;
        format.wBitsPerSample = 16;
        format.nBlockAlign = 2;
        format.nAvgBytesPerSec = pcm_sample_rate * 2;
        if (waveOutOpen(&wave_, WAVE_MAPPER, &format, reinterpret_cast<DWORD_PTR>(event_), 0, CALLBACK_EVENT)
            != MMSYSERR_NOERROR) throw std::runtime_error("No se pudo abrir el dispositivo de sonido de Windows.");
    }

    void reap() {
        while (!queue_.empty()) {
            const auto status = waveOutUnprepareHeader(wave_, &queue_.front()->header, sizeof(WAVEHDR));
            if (status == WAVERR_STILLPLAYING) return;
            if (status != MMSYSERR_NOERROR)
                throw std::runtime_error("No se pudo liberar el búfer de sonido.");
            queue_.pop_front();
        }
    }

    void wait_one() {
        const auto ms = static_cast<DWORD>(queue_.front()->bytes.size() * 1000 / (2 * pcm_sample_rate) + 5000);
        if (WaitForSingleObject(event_, ms) != WAIT_OBJECT_0)
            throw std::runtime_error("Tiempo de espera agotado durante la reproducción.");
        reap();
    }
};
}

std::unique_ptr<Provider> system_fish_provider(std::string voice_id, std::string model, std::string manual_tag) {
    auto key = read_fish_api_key(fish_project_dotenv(executable_path()));
    return fish_provider(std::make_unique<WinHttpTransport>(), std::move(key), std::move(voice_id), std::move(model),
        std::move(manual_tag));
}
std::unique_ptr<PcmOutput> system_pcm_output() { return std::make_unique<WaveOutput>(); }
} // namespace mini_gpt::speech
#else
namespace mini_gpt::speech {
std::unique_ptr<Provider> system_fish_provider(std::string, std::string, std::string) {
    throw std::runtime_error("La salida de voz de la terminal está disponible en Windows.");
}
std::unique_ptr<PcmOutput> system_pcm_output() {
    throw std::runtime_error("La salida PCM está disponible en Windows.");
}
}
#endif
