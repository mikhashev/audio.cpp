// YuE2 takes no input artifacts. A request that carries one is the caller's
// to fix, so it is turned away with InvalidRequestError, which the server
// answers with 400, before anything else in it is read.
#include "engine/models/yue2/audio_tokenizer.h"
#include "engine/models/yue2/request.h"

#include "engine/framework/runtime/errors.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

// The message of the error parsing throws, or empty when it does not.
std::string rejection(const engine::runtime::TaskRequest & request) {
    try {
        (void) engine::models::yue2::parse_yue2_request(request, {});
    } catch (const std::exception & error) {
        return error.what();
    }
    return {};
}

// A server answers these errors to its caller: they name the option, never the file.
bool errors_do_not_echo_the_path() {
    const auto dir = std::filesystem::temp_directory_path();
    engine::runtime::TaskRequest request;
    request.options["style"] = "English acoustic pop";
    request.options["cot"] = "off";
    request.options["semantic_prefix_audio"] = (dir / "yue2_request_test_missing.wav").string();
    const auto missing = rejection(request);
    bool ok = missing.find("semantic_prefix_audio") != std::string::npos &&
        missing.find("yue2_request_test_missing") == std::string::npos;

    // A WAV whose data chunk is empty, and no file at all.
    const auto empty = dir / "yue2_request_test_empty.wav";
    {
        std::ofstream out(empty, std::ios::binary);
        const auto u32 = [&](uint32_t v) { out.write(reinterpret_cast<const char *>(&v), 4); };
        const auto u16 = [&](uint16_t v) { out.write(reinterpret_cast<const char *>(&v), 2); };
        out.write("RIFF", 4); u32(36); out.write("WAVEfmt ", 8); u32(16);
        u16(1); u16(1); u32(16000); u32(32000); u16(2); u16(16);
        out.write("data", 4); u32(0);
    }
    const auto load_error = [](const std::filesystem::path & wav) {
        try {
            (void) engine::models::yue2::load_yue2_audio_tokenizer_input(wav);
        } catch (const std::exception & error) {
            return std::string(error.what());
        }
        return std::string();
    };
    const auto no_audio = load_error(empty);
    std::filesystem::remove(empty);
    const auto gone = load_error(dir / "yue2_request_test_missing.wav");
    for (const auto & message : {no_audio, gone}) {
        ok = ok && message.find("semantic_prefix_audio") != std::string::npos &&
            message.find("yue2_request_test_") == std::string::npos;
    }
    if (!ok) {
        std::cerr << "YuE2 path errors: '" << missing << "', '" << no_audio << "', '" << gone << "'\n";
    }
    return ok;
}

bool rejected(const engine::runtime::TaskRequest & request) {
    try {
        (void) engine::models::yue2::parse_yue2_request(request, {});
    } catch (const std::exception &) {
        return true;
    }
    return false;
}

// semantic_prefix_audio names a recording; parsing checks only that it exists.
// The session tokenizes it, so no WAV content is needed here.
bool semantic_prefix_audio_is_parsed() {
    namespace yue2 = engine::models::yue2;
    const auto audio = std::filesystem::temp_directory_path() / "yue2_request_test_prefix.wav";
    std::ofstream(audio) << "x";
    engine::runtime::TaskRequest request;
    request.options["style"] = "English acoustic pop";
    request.options["semantic_prefix_audio"] = audio.string();
    bool ok = rejected(request);  // the default cot=full has no score for the forced frames
    request.options["cot"] = "off";
    auto parsed = yue2::parse_yue2_request(request, {});
    ok = ok && parsed.semantic_prefix_audio == audio.string() && parsed.semantic_prefix.empty();
    request.options["semantic_prefix"] = "[1,2,3]";
    parsed = yue2::parse_yue2_request(request, {});
    ok = ok && parsed.semantic_prefix_audio.empty() && parsed.semantic_prefix.size() == 3;
    request.options.erase("semantic_prefix");
    request.options.erase("cot");
    request.options["stop_after"] = "prefix";
    parsed = yue2::parse_yue2_request(request, {});
    ok = ok && parsed.stop_after == yue2::Yue2StopAfter::Prefix && parsed.export_semantic;
    request.options["semantic_prefix_audio"] = (audio.parent_path() / "yue2_request_test_missing.wav").string();
    ok = ok && rejected(request);
    request.options.erase("semantic_prefix_audio");
    ok = ok && rejected(request);  // stop_after=prefix has nothing to tokenize
    std::filesystem::remove(audio);
    return ok;
}

}  // namespace

int main() {
    namespace runtime = engine::runtime;
    if (!errors_do_not_echo_the_path()) {
        return 1;
    }
    if (!semantic_prefix_audio_is_parsed()) {
        std::cerr << "semantic_prefix_audio parsing changed\n";
        return 1;
    }
    runtime::TaskRequest request;
    request.options["style"] = "English acoustic pop";
    auto parsed = engine::models::yue2::parse_yue2_request(request, {});
    if (parsed.lyrics_guidance_scale != -1.0F) return 1;
    request.options["guidance_scale"] = "2.4";
    request.options["lyrics_guidance_scale"] = "1.6";
    parsed = engine::models::yue2::parse_yue2_request(request, {});
    if (parsed.cfg_scale != 2.4F || parsed.lyrics_guidance_scale != 1.6F) return 1;
    for (const auto * invalid : {"-1", "20.1", "nan", "inf"}) {
        request.options["lyrics_guidance_scale"] = invalid;
        bool rejected = false;
        try { (void) engine::models::yue2::parse_yue2_request(request, {}); }
        catch (const std::exception &) { rejected = true; }
        if (!rejected) return 1;
    }
    request.options.erase("lyrics_guidance_scale");
    request.input_artifacts.push_back(runtime::make_text_artifact(runtime::ArtifactKind::Custom, "example.state", "x"));
    try {
        (void) engine::models::yue2::parse_yue2_request(request, {});
    } catch (const runtime::InvalidRequestError & error) {
        if (std::string(error.what()) != "Yue2 does not consume input artifacts") {
            std::cerr << "input artifacts turned away with \"" << error.what() << "\"\n";
            return 1;
        }
        std::cout << "yue2 request test passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "input artifacts were not an InvalidRequestError: " << error.what() << '\n';
        return 1;
    }
    std::cerr << "input artifacts were accepted\n";
    return 1;
}
