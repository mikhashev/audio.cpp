#include "../../src/models/yue2/audio_tokenizer_windowing.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
using engine::models::yue2::detail::audio_tokenizer_chunks;
using engine::models::yue2::detail::audio_tokenizer_frames;
using engine::models::yue2::detail::audio_tokenizer_windows;
using engine::models::yue2::detail::AudioTokenizerWindow;
using engine::models::yue2::detail::normalize_channels;
using engine::models::yue2::detail::require_audio_tokenizer_samples;
using engine::models::yue2::detail::resample_frames_linear;
using Ranges = std::vector<std::pair<int64_t, int64_t>>;

constexpr int64_t kRate = 24000;

void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

bool close(float a, float b) {
    return std::fabs(a - b) < 1.0e-6F;
}

bool same(const AudioTokenizerWindow & w, int64_t start, int64_t frames, int64_t keep_begin, int64_t keep_end) {
    return w.start == start && w.frames == frames && w.keep_begin == keep_begin && w.keep_end == keep_end;
}

void test_chunks_drop_only_a_tail_under_the_minimum() {
    const int64_t chunk = 30 * kRate;
    check(audio_tokenizer_chunks(70 * kRate, chunk, kRate) ==
              Ranges{{0, chunk}, {chunk, chunk}, {2 * chunk, 10 * kRate}},
          "70 s split changed");
    check(audio_tokenizer_chunks(60 * kRate, chunk, kRate) == Ranges{{0, chunk}, {chunk, chunk}},
          "exact multiple grew a chunk");
    check(audio_tokenizer_chunks(60 * kRate + kRate - 1, chunk, kRate) == Ranges{{0, chunk}, {chunk, chunk}},
          "tail just under a second was kept");
    check(audio_tokenizer_chunks(60 * kRate + kRate, chunk, kRate) ==
              Ranges{{0, chunk}, {chunk, chunk}, {2 * chunk, kRate}},
          "tail of exactly a second was dropped");
    check(audio_tokenizer_chunks(kRate - 1, chunk, kRate).empty(), "recording under a second produced a chunk");
}

void test_frames_round_to_the_codec_grid() {
    check(audio_tokenizer_frames(70 * kRate, 25, kRate) == 1750, "70 s is not 1750 frames");
    // 240480 samples are exactly 250.5 frames; rint rounds the tie to even.
    check(audio_tokenizer_frames(240480, 25, kRate) == 250, "tie no longer rounds to even");
    check(audio_tokenizer_frames(240481, 25, kRate) == 251, "above the tie no longer rounds up");
    check(audio_tokenizer_frames(240479, 25, kRate) == 250, "below the tie no longer rounds down");
}

void test_resampling_uses_half_pixel_centres() {
    const std::vector<float> two = {0.0F, 10.0F, 1.0F, 20.0F};  // [2 frames, 2 channels]
    const auto same_length = resample_frames_linear(two, 2, 2, 2);
    check(same_length == two, "equal lengths changed the frames");
    const auto up = resample_frames_linear(two, 2, 2, 4);
    const float expected_up[] = {0.0F, 10.0F, 0.25F, 12.5F, 0.75F, 17.5F, 1.0F, 20.0F};
    for (size_t i = 0; i < 8; ++i) {
        check(close(up[i], expected_up[i]), "upsampling does not interpolate at half-pixel centres");
    }
    const std::vector<float> four = {0.0F, 1.0F, 2.0F, 3.0F};  // [4 frames, 1 channel]
    const auto down = resample_frames_linear(four, 4, 1, 2);
    check(close(down[0], 0.5F) && close(down[1], 2.5F), "downsampling does not average neighbouring frames");
}

void test_normalization_is_per_channel_over_the_song() {
    // Channel 0 varies, channel 1 is constant.
    std::vector<float> features = {1.0F, 7.0F, 2.0F, 7.0F, 3.0F, 7.0F, 4.0F, 7.0F};
    normalize_channels(features, 4, 2, 0.0F);
    const float sd = std::sqrt(1.25F);
    const float expected[] = {-1.5F / sd, -0.5F / sd, 0.5F / sd, 1.5F / sd};
    for (int t = 0; t < 4; ++t) {
        check(close(features[static_cast<size_t>(t * 2)], expected[t]), "varying channel normalized wrongly");
    }
    std::vector<float> constant = {7.0F, 7.0F, 7.0F};
    normalize_channels(constant, 3, 1, 1.0e-5F);
    for (const float value : constant) {
        check(value == 0.0F, "constant channel did not normalize to zero");
    }
}

void test_windows_keep_centres_and_reach_both_edges() {
    auto w = audio_tokenizer_windows(100, 512);
    check(w.size() == 1 && same(w[0], 0, 100, 0, 100), "short song is not one padded window");
    w = audio_tokenizer_windows(512, 512);
    check(w.size() == 1 && same(w[0], 0, 512, 0, 512), "exact window is not one window");
    w = audio_tokenizer_windows(513, 512);
    check(w.size() == 2 && same(w[0], 0, 512, 0, 384) && same(w[1], 1, 512, 129, 513),
          "one frame past the window changed");
    w = audio_tokenizer_windows(600, 512);
    check(w.size() == 2 && same(w[0], 0, 512, 0, 384) && same(w[1], 88, 512, 216, 600),
          "end-aligned window changed");
    w = audio_tokenizer_windows(1000, 512);
    check(w.size() == 3 && same(w[0], 0, 512, 0, 384) && same(w[1], 256, 512, 384, 640) &&
              same(w[2], 488, 512, 616, 1000),
          "hop plus end-aligned window changed");
}

void test_later_windows_win_and_every_frame_is_kept() {
    for (int64_t frames = 1; frames <= 3000; ++frames) {
        std::vector<int64_t> owner(static_cast<size_t>(frames), -1);
        for (const auto & w : audio_tokenizer_windows(frames, 512)) {
            check(w.keep_begin >= w.start && w.keep_end <= w.start + w.frames, "window keeps frames it did not read");
            for (int64_t t = w.keep_begin; t < w.keep_end; ++t) {
                owner[static_cast<size_t>(t)] = w.start;
            }
        }
        for (const int64_t start : owner) {
            check(start >= 0, "a frame was kept by no window");
        }
    }
    std::vector<int64_t> owner(1000, -1);
    for (const auto & w : audio_tokenizer_windows(1000, 512)) {
        for (int64_t t = w.keep_begin; t < w.keep_end; ++t) owner[static_cast<size_t>(t)] = w.start;
    }
    check(owner[615] == 256 && owner[616] == 488 && owner[639] == 488, "overlap is not taken from the later window");
}

bool rejects_samples(int64_t samples) {
    try {
        require_audio_tokenizer_samples(samples, kRate);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

void test_recordings_under_a_second_are_rejected_before_loading() {
    check(rejects_samples(0), "empty recording was accepted");
    check(rejects_samples(kRate - 1), "one sample under a second was accepted");
    check(!rejects_samples(kRate), "exactly one second was rejected");
    check(!rejects_samples(30 * kRate), "30 s was rejected");
}

void test_invalid_shapes_throw() {
    bool threw = false;
    try { (void) audio_tokenizer_windows(0, 512); } catch (const std::runtime_error &) { threw = true; }
    check(threw, "empty song was windowed");
    threw = false;
    try { (void) resample_frames_linear({1.0F}, 1, 2, 1); } catch (const std::runtime_error &) { threw = true; }
    check(threw, "mis-shaped frames were resampled");
}

}  // namespace

int main() {
    try {
        test_chunks_drop_only_a_tail_under_the_minimum();
        test_frames_round_to_the_codec_grid();
        test_resampling_uses_half_pixel_centres();
        test_normalization_is_per_channel_over_the_song();
        test_windows_keep_centres_and_reach_both_edges();
        test_later_windows_win_and_every_frame_is_kept();
        test_recordings_under_a_second_are_rejected_before_loading();
        test_invalid_shapes_throw();
    } catch (const std::exception & error) {
        std::cerr << "yue2 audio tokenizer windowing test failed: " << error.what() << '\n';
        return 1;
    }
    std::cout << "yue2 audio tokenizer windowing test passed\n";
    return 0;
}
