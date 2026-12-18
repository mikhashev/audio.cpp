#include "engine/models/seed_vc/whisper_content.h"

#include "engine/framework/audio/dsp.h"
#include "engine/framework/audio/mel_spectrogram_frontend.h"
#include "engine/framework/audio/waveform_ops.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace engine::models::seed_vc {

std::vector<float> compute_whisper_log_mel(const std::vector<float> & waveform_16k, size_t threads) {
    constexpr int64_t kOutputFrames = 3000;
    if (1 + static_cast<int64_t>(waveform_16k.size()) / 160 <= kOutputFrames) {
        throw std::runtime_error("Seed-VC Whisper frontend STFT shape mismatch");
    }
    engine::audio::MelSpectrogramFrontendConfig config;
    config.sample_rate = 16000;
    config.n_fft = 400;
    config.hop_length = 160;
    config.win_length = 400;
    config.n_mels = 80;
    config.stft_center = true;
    config.waveform_padding = engine::audio::MelWaveformPadding::None;
    config.spectrum_mode = engine::audio::MelSpectrumMode::PowerDuringProjection;
    config.value_transform = engine::audio::MelValueTransform::Log10;
    config.log_floor = 1.0e-10;
    config.max_frames = kOutputFrames;
    config.log_dynamic_range = 8.0f;
    config.log_shift = 4.0f;
    config.log_divisor = 4.0f;
    return engine::audio::get_cached_mel_spectrogram_frontend(config)
        ->extract_mono(waveform_16k, threads).values;
}

SeedVcWhisperContentEncoder::SeedVcWhisperContentEncoder(
    std::shared_ptr<const engine::assets::TensorSource> source,
    engine::core::BackendConfig backend,
    engine::assets::TensorStorageType storage_type) {
    engine::modules::WhisperFrontendComponentConfig component_config;
    component_config.name = "seed_vc.whisper.encoder";
    component_config.matmul_weight_storage_type = storage_type;
    component_config.conv_weight_storage_type = storage_type;
    frontend_ = engine::modules::WhisperFrontendComponent::load_hf_encoder_layout(
        std::move(source),
        std::move(backend),
        std::move(component_config));
}

SeedVcWhisperContentEncoder::~SeedVcWhisperContentEncoder() = default;
SeedVcWhisperContentEncoder::SeedVcWhisperContentEncoder(SeedVcWhisperContentEncoder &&) noexcept = default;
SeedVcWhisperContentEncoder & SeedVcWhisperContentEncoder::operator=(SeedVcWhisperContentEncoder &&) noexcept = default;

int64_t SeedVcWhisperContentEncoder::channels() const noexcept {
    return frontend_.channels();
}

std::vector<float> SeedVcWhisperContentEncoder::extract_16k_mono(
    const std::vector<float> & waveform_16k,
    size_t threads) const {
    const auto & config = frontend_.config();
    const int64_t channels = config.n_audio_state;
    // Whisper sees at most 30 s, so a longer source is encoded in 30 s windows that overlap
    // by 5 s, and each window after the first drops the 250 frames (5 s at 50 frames/s) it
    // shares with the one before, as the reference implementation's v1 inference does.
    constexpr int64_t kWhisperSamples = 480000;
    constexpr int64_t kOverlapSamples = 80000;
    constexpr int64_t kOverlapFrames = 250;
    const auto encode_window = [&](const std::vector<float> & window) {
        const int64_t wanted_frames = static_cast<int64_t>(window.size()) / 320 + 1;
        const auto log_mel = compute_whisper_log_mel(
            engine::audio::copy_or_zero_pad_samples_to_count(window, kWhisperSamples),
            threads);
        const auto full = frontend_.encode_log_mel(log_mel);
        const int64_t frames = std::min<int64_t>(wanted_frames, config.n_audio_ctx);
        return std::vector<float>(full.begin(), full.begin() + static_cast<std::ptrdiff_t>(frames * channels));
    };
    const int64_t total = static_cast<int64_t>(waveform_16k.size());
    if (total <= kWhisperSamples) {
        return encode_window(waveform_16k);
    }

    std::vector<float> out;
    std::vector<float> buffer;
    int64_t traversed = 0;
    bool first = true;
    while (traversed < total) {
        std::vector<float> window;
        if (first) {
            window.assign(waveform_16k.begin(), waveform_16k.begin() + static_cast<std::ptrdiff_t>(kWhisperSamples));
        } else {
            window = buffer;
            const int64_t end = std::min<int64_t>(traversed + kWhisperSamples - kOverlapSamples, total);
            window.insert(
                window.end(),
                waveform_16k.begin() + static_cast<std::ptrdiff_t>(traversed),
                waveform_16k.begin() + static_cast<std::ptrdiff_t>(end));
        }
        const auto features = encode_window(window);
        const int64_t frames = static_cast<int64_t>(features.size()) / channels;
        const int64_t skip = first ? 0 : std::min<int64_t>(kOverlapFrames, frames);
        out.insert(out.end(), features.begin() + static_cast<std::ptrdiff_t>(skip * channels), features.end());
        buffer.assign(
            window.begin() + static_cast<std::ptrdiff_t>(
                std::max<int64_t>(0, static_cast<int64_t>(window.size()) - kOverlapSamples)),
            window.end());
        traversed += first ? kWhisperSamples : static_cast<int64_t>(window.size()) - kOverlapSamples;
        first = false;
    }
    return out;
}

}  // namespace engine::models::seed_vc
