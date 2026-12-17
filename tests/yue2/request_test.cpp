// YuE2 takes no input artifacts. A request that carries one is the caller's
// to fix, so it is turned away with InvalidRequestError, which the server
// answers with 400, before anything else in it is read.
#include "engine/models/yue2/request.h"

#include "engine/framework/runtime/errors.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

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
