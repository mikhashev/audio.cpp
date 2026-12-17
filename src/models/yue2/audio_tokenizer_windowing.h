#pragma once

// Host-side steps of the YuE2 audio tokenizer: the MERT chunk plan, the
// resampling of MERT frames onto the 25 Hz codec grid, the per-channel
// normalization over the song, and the windows of the head with the frames
// each one keeps.
//
// Ported from yue2.cpp src/audio-tokenizer.h.
// Copyright (c) 2023-2026 The yue2.cpp authors. MIT License.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace engine::models::yue2::detail {

// Independent MERT chunks of chunk_samples. A tail shorter than min_samples is
// dropped; the codec grid still covers the whole recording.
inline std::vector<std::pair<int64_t, int64_t>> audio_tokenizer_chunks(
    int64_t samples,
    int64_t chunk_samples,
    int64_t min_samples) {
    if (samples < 0 || chunk_samples < 1 || min_samples < 1) {
        throw std::runtime_error("Yue2 audio tokenizer chunk plan needs positive sizes");
    }
    std::vector<std::pair<int64_t, int64_t>> out;
    for (int64_t begin = 0; begin < samples; begin += chunk_samples) {
        const int64_t length = std::min(chunk_samples, samples - begin);
        if (length < min_samples) {
            break;
        }
        out.push_back({begin, length});
    }
    return out;
}

// The tokenizer reads at least one second; checked before any weight loads.
inline void require_audio_tokenizer_samples(int64_t samples, int64_t sample_rate) {
    if (samples < sample_rate) {
        throw std::runtime_error("Yue2 semantic_prefix_audio is shorter than one second");
    }
}

// Codec frames of a recording: round(seconds * frame_rate).
inline int64_t audio_tokenizer_frames(int64_t samples, int64_t frame_rate, int64_t sample_rate) {
    return static_cast<int64_t>(std::rint(static_cast<double>(samples) * static_cast<double>(frame_rate) /
                                          static_cast<double>(sample_rate)));
}

// Linear resampling of time-major frames [frames_in, channels] onto
// frames_out frames, with half-pixel alignment and clamped edges.
inline std::vector<float> resample_frames_linear(
    const std::vector<float> & frames,
    int64_t frames_in,
    int64_t channels,
    int64_t frames_out) {
    if (frames_in < 1 || frames_out < 1 || channels < 1 ||
        static_cast<int64_t>(frames.size()) != frames_in * channels) {
        throw std::runtime_error("Yue2 audio tokenizer resampling needs nonempty frames");
    }
    std::vector<float> out(static_cast<size_t>(frames_out * channels));
    const double scale = static_cast<double>(frames_in) / static_cast<double>(frames_out);
    for (int64_t t = 0; t < frames_out; ++t) {
        const double source = std::max(0.0, (static_cast<double>(t) + 0.5) * scale - 0.5);
        const int64_t i0 = std::min(static_cast<int64_t>(source), frames_in - 1);
        const int64_t i1 = std::min(i0 + 1, frames_in - 1);
        const float w = static_cast<float>(source - static_cast<double>(i0));
        for (int64_t c = 0; c < channels; ++c) {
            out[static_cast<size_t>(t * channels + c)] =
                (1.0F - w) * frames[static_cast<size_t>(i0 * channels + c)] +
                w * frames[static_cast<size_t>(i1 * channels + c)];
        }
    }
    return out;
}

// Centres every channel over the song and divides it by its population
// standard deviation plus eps.
inline void normalize_channels(std::vector<float> & features, int64_t frames, int64_t channels, float eps) {
    if (frames < 1 || channels < 1 || static_cast<int64_t>(features.size()) != frames * channels) {
        throw std::runtime_error("Yue2 audio tokenizer normalization needs nonempty features");
    }
    for (int64_t c = 0; c < channels; ++c) {
        double sum = 0.0;
        for (int64_t t = 0; t < frames; ++t) {
            sum += features[static_cast<size_t>(t * channels + c)];
        }
        const double mean = sum / static_cast<double>(frames);
        double squares = 0.0;
        for (int64_t t = 0; t < frames; ++t) {
            const double d = features[static_cast<size_t>(t * channels + c)] - mean;
            squares += d * d;
        }
        const float inverse =
            1.0F / (static_cast<float>(std::sqrt(squares / static_cast<double>(frames))) + eps);
        for (int64_t t = 0; t < frames; ++t) {
            float & value = features[static_cast<size_t>(t * channels + c)];
            value = static_cast<float>(value - mean) * inverse;
        }
    }
}

struct AudioTokenizerWindow {
    int64_t start = 0;       // first frame the window reads
    int64_t frames = 0;      // frames read; the rest of the window is zero padding
    int64_t keep_begin = 0;  // codes [keep_begin, keep_end) are taken from this window
    int64_t keep_end = 0;
};

// Windows of `window` frames hopping by half a window, plus one aligned to the
// end of the song when the hops miss it. Each keeps its centre half; the first
// and the last keep their outer quarter up to the song edges. Applied in order,
// a later window overwrites the codes an earlier one kept.
inline std::vector<AudioTokenizerWindow> audio_tokenizer_windows(int64_t frames, int64_t window) {
    if (frames < 1 || window < 4) {
        throw std::runtime_error("Yue2 audio tokenizer windows need frames and a window of at least 4");
    }
    std::vector<int64_t> starts;
    for (int64_t s = 0; s < std::max<int64_t>(1, frames - window + 1); s += window / 2) {
        starts.push_back(s);
    }
    if (starts.back() + window < frames) {
        starts.push_back(std::max<int64_t>(0, frames - window));
    }
    std::vector<AudioTokenizerWindow> out;
    out.reserve(starts.size());
    for (const int64_t start : starts) {
        AudioTokenizerWindow w;
        w.start = start;
        w.frames = std::min(window, frames - start);
        w.keep_begin = start + (start == 0 ? 0 : window / 4);
        w.keep_end = start + w.frames - (start + w.frames >= frames ? 0 : window / 4);
        out.push_back(w);
    }
    return out;
}

}  // namespace engine::models::yue2::detail
