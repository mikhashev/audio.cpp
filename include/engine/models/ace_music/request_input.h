#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace engine::models::ace_music {

constexpr int64_t kMusicCodeCount = 32768;
constexpr int64_t kCodeRate = 25;
constexpr int64_t kLatentChannels = 128;
// The language model's context holds no more codes than this, so no source holds more.
constexpr int64_t kMaxSourceFrames = 24576;
constexpr uint64_t kMaxScoreBytes = 256 * 1024;
constexpr uint64_t kMaxSourceTokensBytes = 1024 * 1024;
constexpr uint64_t kMaxSourceLatentsBytes = static_cast<uint64_t>(kMaxSourceFrames) * kLatentChannels * sizeof(float);

// Music codes as a JSON array or a comma separated list. Every code is a plain
// decimal number in [0, 32768) and numbers are told apart by a separator; a
// sign, a NUL byte, an unread rest of the text and more than kMaxSourceFrames
// codes are refused (InvalidRequestError).
std::vector<int32_t> parse_music_codes(const std::string & text, const std::string & option);

// The bytes of a file a request option names, read whole. Refused with an
// InvalidRequestError: when the process does not allow request files (a
// server, runtime/local_files.h), a path with a NUL byte, a network or device
// path (a root name that is not a drive), anything that is not a regular
// file, and a file over max_bytes (checked before any byte is read).
std::vector<std::byte> read_request_file(const std::string & option, const std::string & path, uint64_t max_bytes);
std::string read_request_text_file(const std::string & option, const std::string & path, uint64_t max_bytes);

// The inline option (at most max_bytes), or the file the _file option names,
// read under the limits of read_request_file; empty when neither is given. A
// request that gives both is refused, so the file is never silently skipped.
std::string text_option_or_file(const std::unordered_map<std::string, std::string> & options,
                                const std::string & inline_name, const std::string & file_name, uint64_t max_bytes);

// The latents of a continuation's source: the payload of its source_latents
// artifact (nullptr when the request carries none), or the file
// source_latents_file names. Neither, or both, is refused.
std::vector<float> source_latents_input(const std::unordered_map<std::string, std::string> & options,
                                        const std::vector<std::byte> * artifact);

// 128 float32 per frame, from the bytes of a source's latents file or artifact.
std::vector<float> latents_from_bytes(const std::vector<std::byte> & bytes, const std::string & what);

// Every latent is finite; a NaN or an infinity is refused before any decode.
void require_finite_latents(const std::vector<float> & latents, const std::string & what);

// The frames [first, last) of a source of `available` frames that source_start
// and source_end (seconds; end -1 or absent is the end of the source) name,
// both even. A negative or NaN start, a negative or NaN end other than -1
// and an empty section are refused; a value past the source is the source's end.
struct SourceSection {
    int64_t first = 0, last = 0;
};
SourceSection source_section(std::optional<float> start, std::optional<float> end, int64_t available);

// Frames of the window up to which the audio is final. It never falls behind
// the frames already committed: a window that starts inside the committed
// part and holds back half of itself would otherwise end before them.
int64_t window_stable_end(int64_t committed_frames, int64_t window_start, int64_t window_end, int64_t max_overlap,
                          bool final);

// Audio frames (samples per channel) over which the audio left pending fades
// into a window whose decode holds `window_frames` of them from the commit
// point: the fade is over by the end of the window, so a short window does
// not leave the old audio in.
int64_t crossfade_frames(int64_t pending_frames, int64_t window_frames);

}  // namespace engine::models::ace_music
