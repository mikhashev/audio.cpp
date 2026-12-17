// language=auto on a plain Whisper checkpoint: the session reports the detected language in the transcript, in the
// final result and in streaming events, and transcribes exactly as with that language given explicitly.
//
// Requires models/whisper-large-v3-turbo-GGUF/whisper-large-v3-turbo-q8_0.gguf (package whisper_large_v3_turbo_q8_0,
// see docs/models/crisperwhisper.md); without it the test SKIPs via SKIP_RETURN_CODE. Options:
//   --model <gguf>      another checkpoint of the family
//   --audio <wav>       another recording (default assets/resources/sample_16k.wav, English speech)
//   --expect <code>     the language the recording is in (default en)
//   --backend cpu|cuda  default cpu

#include "engine/framework/audio/wav_reader.h"
#include "engine/framework/runtime/model.h"
#include "engine/framework/runtime/registry.h"
#include "engine/framework/runtime/session.h"

#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>

#ifndef ENGINE_REPO_ROOT
#define ENGINE_REPO_ROOT "."
#endif

namespace {

namespace runtime = engine::runtime;
constexpr int kExitSkip = 125;

std::string arg_value(int argc, char ** argv, const std::string & name, const std::string & fallback) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    return fallback;
}

runtime::TaskRequest request_for(const engine::audio::WavData & wav, const std::string & language) {
    runtime::TaskRequest request;
    request.audio_input = runtime::AudioBuffer{wav.sample_rate, wav.channels, wav.samples};
    request.options["language"] = language;
    return request;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::filesystem::path root(ENGINE_REPO_ROOT);
    const std::filesystem::path model_path = arg_value(argc, argv, "--model",
        (root / "models/whisper-large-v3-turbo-GGUF/whisper-large-v3-turbo-q8_0.gguf").string());
    const std::filesystem::path audio_path =
        arg_value(argc, argv, "--audio", (root / "assets/resources/sample_16k.wav").string());
    const std::string expect = arg_value(argc, argv, "--expect", "en");
    const std::string backend = arg_value(argc, argv, "--backend", "cpu");
    for (const auto & path : {model_path, audio_path}) {
        if (!std::filesystem::exists(path)) {
            std::printf("SKIP: %s not found\n", path.string().c_str());
            return kExitSkip;
        }
    }
    try {
        auto registry = runtime::make_default_registry();
        runtime::ModelLoadRequest load;
        load.model_path = model_path;
        load.family_hint = "crisperwhisper";
        auto model = registry.load(load);
        runtime::SessionOptions options;
        options.backend.type = backend == "cuda" ? engine::core::BackendType::Cuda : engine::core::BackendType::Cpu;
        options.backend.threads = 4;
        const auto wav = engine::audio::read_wav_f32(audio_path);

        int failures = 0;
        const auto check = [&](bool ok, const std::string & what) {
            if (!ok) {
                std::fprintf(stderr, "FAIL: %s\n", what.c_str());
                ++failures;
            }
        };

        auto offline_session = model->create_task_session({runtime::VoiceTaskKind::Asr, runtime::RunMode::Offline},
            options);
        auto * offline = dynamic_cast<runtime::IOfflineVoiceTaskSession *>(offline_session.get());
        if (offline == nullptr) {
            throw std::runtime_error("crisperwhisper has no offline session");
        }
        const auto run = [&](const std::string & language) {
            const auto request = request_for(wav, language);
            offline->prepare(runtime::build_preparation_request(request));
            return offline->run(request);
        };
        const auto detected = run("auto");
        const auto explicit_language = run(expect);
        check(detected.text_output.has_value() && explicit_language.text_output.has_value(), "no transcript");
        if (failures == 0) {
            check(detected.text_output->language == expect,
                "auto reported \"" + detected.text_output->language + "\", expected \"" + expect + "\"");
            check(explicit_language.text_output->language == expect,
                "an explicit language is reported as given, got \"" + explicit_language.text_output->language + "\"");
            check(!detected.text_output->text.empty() && detected.text_output->text == explicit_language.text_output->text,
                "auto \"" + detected.text_output->text + "\" differs from language=" + expect + " \"" +
                    explicit_language.text_output->text + "\"");
        }

        // Streaming: every event and the final result carry the detected language.
        auto streaming_session = model->create_task_session(
            {runtime::VoiceTaskKind::Asr, runtime::RunMode::Streaming}, options);
        auto * streaming = dynamic_cast<runtime::IStreamingVoiceTaskSession *>(streaming_session.get());
        if (streaming == nullptr) {
            throw std::runtime_error("crisperwhisper has no streaming session");
        }
        const auto request = request_for(wav, "auto");
        streaming->prepare(runtime::build_preparation_request(request));
        streaming->start_stream(request);
        std::string streamed;
        while (const auto event = streaming->next_stream_event()) {
            if (event->partial_text) {
                check(event->partial_text->language == expect,
                    "stream event language \"" + event->partial_text->language + "\"");
                streamed += event->partial_text->text;
            }
        }
        const auto final_result = streaming->finalize();
        check(final_result.text_output.has_value() && final_result.text_output->language == expect,
            "streaming final result language");
        std::printf("auto: language=%s text=\"%s\"\nstreamed: \"%s\"\n", detected.text_output->language.c_str(),
            detected.text_output->text.c_str(), streamed.c_str());
        if (failures == 0) {
            std::printf("crisperwhisper language=auto session test passed\n");
        }
        return failures == 0 ? 0 : 1;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "FAIL: %s\n", error.what());
        return 1;
    }
}
