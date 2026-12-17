#pragma once

// Audio to YuE2 semantic codes: the realaudio tokenizer head of Mothersuperior
// on the MERT-v2-FullSong encoder. Ported from yue2.cpp src/audio-tokenizer.h.
// Copyright (c) 2023-2026 The yue2.cpp authors. MIT License.

#include "engine/framework/core/execution_context.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace engine::models::yue2 {

struct Yue2AudioTokenizerConfig {
    std::string base_model;
    int64_t mert_layer = 20;
    int64_t chunk_seconds = 30;
    int64_t frame_rate = 25;
    int64_t window = 512;
    int64_t hidden_size = 512;
    int64_t layers = 8;
    int64_t attention_heads = 8;
    int64_t intermediate_size = 2048;
    int64_t vocab_size = 32768;
    float layer_norm_eps = 1.0e-5F;
    float instance_norm_eps = 1.0e-5F;
};

// The yue2-tokenizer.config_json metadata of a head GGUF.
Yue2AudioTokenizerConfig parse_yue2_audio_tokenizer_config(const std::string & json);

// The MERT GGUF yue2.cpp keeps beside a head GGUF: the repository name of the
// head's base model with the quant suffix of the head file, e.g.
// yue2-mothersuperior-realaudio-tokenizer-v4-Q8_0.gguf -> MERT-v2-FullSong-Q8_0.gguf.
std::filesystem::path yue2_audio_tokenizer_mert_beside(
    const std::filesystem::path & head_gguf,
    const std::string & base_model);

// A WAV file as the mono 24 kHz waveform the tokenizer reads.
std::vector<float> load_yue2_audio_tokenizer_input(const std::filesystem::path & wav);

class Yue2AudioTokenizer {
public:
    static constexpr int kSampleRate = 24000;

    Yue2AudioTokenizer(
        const std::filesystem::path & head_gguf,
        const std::filesystem::path & mert_gguf,
        core::ExecutionContext & execution);
    ~Yue2AudioTokenizer();

    Yue2AudioTokenizer(const Yue2AudioTokenizer &) = delete;
    Yue2AudioTokenizer & operator=(const Yue2AudioTokenizer &) = delete;

    const Yue2AudioTokenizerConfig & config() const noexcept;

    // Mono samples at kSampleRate to codec indices in [0, vocab_size), one per
    // frame at frame_rate.
    std::vector<int32_t> tokenize(const std::vector<float> & audio);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace engine::models::yue2
