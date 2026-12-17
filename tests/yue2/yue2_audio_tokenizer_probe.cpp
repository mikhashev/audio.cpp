// YuE2 audio tokenizer probe: tokenizes a WAV and, given reference codes,
// reports how many frames agree. The reference is the comma-separated list
// yue2.cpp's yue-tokenize writes, or a JSON array such as a semantic artifact.
// Without the tokenizer, MERT or audio files the probe reports a skip and
// exits 77; that is not a pass. --mert defaults to the MERT GGUF beside the
// tokenizer with the same quant suffix.
//
// Example:
//   yue2_audio_tokenizer_probe --tokenizer yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0.gguf
//       --mert MERT-v2-FullSong-Q8_0.gguf --audio song_24k.wav --reference codes.csv
//       --backend cuda --out ours.json --min-match 0.9

#include "engine/framework/assets/gguf_metadata.h"
#include "engine/framework/core/backend.h"
#include "engine/framework/core/execution_context.h"
#include "engine/models/yue2/audio_tokenizer.h"
#include "engine/models/yue2/types.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int kSkip = 77;

std::string arg_value(int argc, char ** argv, const std::string & name, const std::string & fallback = {}) {
    for (int i = 1; i + 1 < argc; ++i) {
        if (argv[i] == name) {
            return argv[i + 1];
        }
    }
    return fallback;
}

engine::core::BackendType parse_backend(const std::string & value) {
    if (value == "cpu") return engine::core::BackendType::Cpu;
    if (value == "cuda") return engine::core::BackendType::Cuda;
    if (value == "vulkan") return engine::core::BackendType::Vulkan;
    throw std::runtime_error("unsupported backend: " + value);
}

std::vector<int32_t> read_codes(const std::filesystem::path & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open " + path.string());
    }
    std::stringstream text;
    text << in.rdbuf();
    std::vector<int32_t> codes;
    std::string token;
    for (const char c : text.str()) {
        if (c >= '0' && c <= '9') {
            token.push_back(c);
        } else if (!token.empty()) {
            codes.push_back(std::stoi(token));
            token.clear();
        }
    }
    if (!token.empty()) {
        codes.push_back(std::stoi(token));
    }
    return codes;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const std::filesystem::path tokenizer = arg_value(argc, argv, "--tokenizer");
        const std::filesystem::path audio_path = arg_value(argc, argv, "--audio");
        const std::string reference = arg_value(argc, argv, "--reference");
        const std::string out_path = arg_value(argc, argv, "--out");
        const double min_match = std::stod(arg_value(argc, argv, "--min-match", "0"));
        if (tokenizer.empty() || audio_path.empty()) {
            std::cerr << "usage: yue2_audio_tokenizer_probe --tokenizer head.gguf --audio song.wav [--mert mert.gguf]"
                         " [--reference codes] [--out codes.json] [--min-match 0..1]"
                         " [--backend cpu|cuda|vulkan] [--threads N]\n";
            return 2;
        }
        if (!std::filesystem::exists(tokenizer) || !std::filesystem::exists(audio_path)) {
            std::cout << "SKIP: tokenizer or audio not found\n";
            return kSkip;
        }
        std::filesystem::path mert = arg_value(argc, argv, "--mert");
        if (mert.empty()) {
            const auto config = engine::models::yue2::parse_yue2_audio_tokenizer_config(
                engine::assets::GgufMetadata(tokenizer).require_string("yue2-tokenizer.config_json"));
            mert = engine::models::yue2::yue2_audio_tokenizer_mert_beside(tokenizer, config.base_model);
        }
        if (!std::filesystem::exists(mert)) {
            std::cout << "SKIP: MERT GGUF not found\n";
            return kSkip;
        }
        engine::core::BackendConfig backend_config;
        backend_config.type = parse_backend(arg_value(argc, argv, "--backend", "cpu"));
        backend_config.threads = std::stoi(arg_value(argc, argv, "--threads", "8"));
        engine::core::ExecutionContext execution(backend_config);

        const auto audio = engine::models::yue2::load_yue2_audio_tokenizer_input(audio_path);
        const auto load_start = std::chrono::steady_clock::now();
        engine::models::yue2::Yue2AudioTokenizer model(tokenizer, mert, execution);
        const auto run_start = std::chrono::steady_clock::now();
        const auto codes = model.tokenize(audio);
        const auto run_end = std::chrono::steady_clock::now();
        // A second pass reuses the uploaded weights and must give the same codes.
        const auto again = model.tokenize(audio);
        const auto again_end = std::chrono::steady_clock::now();
        const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
        std::cout << "frames=" << codes.size()
                  << " seconds=" << static_cast<double>(audio.size()) / engine::models::yue2::Yue2AudioTokenizer::kSampleRate
                  << " load_ms=" << ms(load_start, run_start) << " first_tokenize_ms=" << ms(run_start, run_end)
                  << " warm_tokenize_ms=" << ms(run_end, again_end) << '\n';
        if (again != codes) {
            std::cerr << "FAIL: a second pass gave different codes\n";
            return 1;
        }
        if (!out_path.empty()) {
            std::ofstream(out_path, std::ios::binary) << engine::models::yue2::semantic_codes_to_json(codes);
        }
        if (reference.empty()) {
            return 0;
        }
        const auto expected = read_codes(reference);
        const size_t common = std::min(expected.size(), codes.size());
        size_t matches = 0;
        int64_t first_mismatch = -1;
        for (size_t i = 0; i < common; ++i) {
            if (codes[i] == expected[i]) {
                ++matches;
            } else if (first_mismatch < 0) {
                first_mismatch = static_cast<int64_t>(i);
            }
        }
        const double rate = expected.empty() ? 0.0 : static_cast<double>(matches) / static_cast<double>(expected.size());
        std::cout << "reference_frames=" << expected.size() << " matching=" << matches << " match_rate=" << rate
                  << " first_mismatch=" << first_mismatch << '\n';
        if (expected.size() != codes.size() || rate < min_match) {
            std::cerr << "FAIL: frame count or match rate below --min-match\n";
            return 1;
        }
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "yue2_audio_tokenizer_probe failed: " << error.what() << '\n';
        return 1;
    }
}
