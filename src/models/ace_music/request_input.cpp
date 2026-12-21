// What the ACE Music session takes from a request before any model work: music
// codes, files named by options, source latents and the section of a source.
#include "engine/models/ace_music/request_input.h"

#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/local_files.h"
#include "engine/framework/runtime/options.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>

namespace engine::models::ace_music {
namespace {

bool is_separator(char c) {
    return c == ',' || c == '[' || c == ']' || c == ' ' || c == '\n' || c == '\r' || c == '\t';
}

bool is_separator_slash(char c) {
    return c == '\\' || c == '/';
}

} // namespace

std::vector<int32_t> parse_music_codes(const std::string & text, const std::string & option) {
    const auto invalid = [&] {
        return runtime::InvalidRequestError("ACE Music " + option + " must hold music codes in [0, 32768), "
                                            "each a plain decimal number set apart by a comma or a space");
    };
    if (text.find('\0') != std::string::npos)
        throw invalid();
    std::vector<int32_t> codes;
    const char * const end = text.data() + text.size();
    for (const char * p = text.data(); p < end;) {
        if (is_separator(*p)) {
            ++p;
            continue;
        }
        if (*p < '0' || *p > '9')
            throw invalid();
        long long value = 0;
        const auto parsed = std::from_chars(p, end, value);
        if (parsed.ec != std::errc() || value >= kMusicCodeCount)
            throw invalid();
        // The number is followed by a separator or the end: "12+34" and "1.5" are not two codes.
        if (parsed.ptr < end && !is_separator(*parsed.ptr))
            throw invalid();
        if (static_cast<int64_t>(codes.size()) >= kMaxSourceFrames)
            throw runtime::InvalidRequestError("ACE Music " + option + " holds more than 24576 music codes");
        codes.push_back(static_cast<int32_t>(value));
        p = parsed.ptr;
    }
    if (codes.empty())
        throw runtime::InvalidRequestError("ACE Music " + option + " holds no music code");
    return codes;
}

std::vector<std::byte> read_request_file(const std::string & option, const std::string & path, uint64_t max_bytes) {
    if (!runtime::request_local_files_allowed())
        throw runtime::InvalidRequestError("ACE Music " + option + " is not read by a server: send the content in the request instead");
    if (path.find('\0') != std::string::npos)
        throw runtime::InvalidRequestError("ACE Music " + option + " is not a file path");
    // A network share leaks the credentials of the account that opens it, and a device path is no file.
    if (path.size() >= 2 && is_separator_slash(path[0]) && is_separator_slash(path[1]))
        throw runtime::InvalidRequestError("ACE Music " + option + " must be a local file, not a network or device path");
    // One message for every way the file can fail, naming the option and not the path: a caller learns
    // nothing of which files exist, how large they are or whether they open.
    const auto unreadable = [&] {
        return runtime::InvalidRequestError("ACE Music " + option + " is not a readable regular file of at most " +
                                            std::to_string(max_bytes) + " bytes");
    };
    const auto file = std::filesystem::u8path(path);
    std::error_code error;
    if (!std::filesystem::is_regular_file(file, error))
        throw unreadable();
    const auto size = std::filesystem::file_size(file, error);
    if (error || static_cast<uint64_t>(size) > max_bytes)
        throw unreadable();
    std::ifstream input(file, std::ios::binary);
    if (!input)
        throw unreadable();
    std::vector<std::byte> bytes(static_cast<size_t>(size));
    if (!bytes.empty() && !input.read(reinterpret_cast<char *>(bytes.data()), static_cast<std::streamsize>(bytes.size())))
        throw unreadable();
    return bytes;
}

std::string read_request_text_file(const std::string & option, const std::string & path, uint64_t max_bytes) {
    const auto bytes = read_request_file(option, path, max_bytes);
    return {reinterpret_cast<const char *>(bytes.data()), bytes.size()};
}

std::string text_option_or_file(const std::unordered_map<std::string, std::string> & options,
                                const std::string & inline_name, const std::string & file_name, uint64_t max_bytes) {
    const auto value = runtime::find_option(options, {inline_name});
    const auto file = runtime::find_option(options, {file_name});
    const bool has_value = value && !value->empty();
    const bool has_file = file && !file->empty();
    if (has_value && has_file)
        throw runtime::InvalidRequestError("ACE Music takes " + inline_name + " or " + file_name + ", not both");
    if (has_value) {
        if (value->size() > max_bytes)
            throw runtime::InvalidRequestError("ACE Music " + inline_name + " is larger than " + std::to_string(max_bytes) + " bytes");
        return *value;
    }
    if (has_file)
        return read_request_text_file(file_name, *file, max_bytes);
    return {};
}

std::vector<float> source_latents_input(const std::unordered_map<std::string, std::string> & options,
                                        const std::vector<std::byte> * artifact) {
    const auto file = runtime::find_option(options, {"source_latents_file"}).value_or("");
    if (artifact && !file.empty())
        throw runtime::InvalidRequestError("ACE Music takes a source_latents artifact or source_latents_file, not both");
    if (artifact)
        return latents_from_bytes(*artifact, "source_latents artifact");
    if (file.empty())
        throw runtime::InvalidRequestError("ACE Music source_tokens needs the latents of the source song: "
                                           "a source_latents artifact, or source_latents_file on a command line");
    return latents_from_bytes(read_request_file("source_latents_file", file, kMaxSourceLatentsBytes), "source_latents_file");
}

std::vector<float> latents_from_bytes(const std::vector<std::byte> & bytes, const std::string & what) {
    constexpr size_t frame_bytes = kLatentChannels * sizeof(float);
    if (bytes.empty() || bytes.size() % frame_bytes)
        throw runtime::InvalidRequestError("ACE Music " + what + " must be raw float32 latents, 128 per frame");
    if (bytes.size() > kMaxSourceLatentsBytes)
        throw runtime::InvalidRequestError("ACE Music " + what + " holds more than 24576 frames");
    std::vector<float> latents(bytes.size() / sizeof(float));
    std::memcpy(latents.data(), bytes.data(), bytes.size());
    require_finite_latents(latents, what);
    return latents;
}

void require_finite_latents(const std::vector<float> & latents, const std::string & what) {
    for (const float value : latents)
        if (!std::isfinite(value))
            throw runtime::InvalidRequestError("ACE Music " + what + " holds a value that is not a finite number");
}

SourceSection source_section(std::optional<float> start, std::optional<float> end, int64_t available) {
    if (start && !(*start >= 0))
        throw runtime::InvalidRequestError("ACE Music source_start must not be negative");
    // -1 is the end of the source, as in acemusic.cpp. NaN is refused like a negative value.
    if (end && !(*end >= 0) && *end != -1)
        throw runtime::InvalidRequestError("ACE Music source_end must not be negative (-1 is the end of the source)");
    // Clamp in double, then cast: a value of 1e20 seconds is the end of the source, not an overflow.
    const double limit = static_cast<double>(std::max<int64_t>(available, 0));
    const auto frame = [&](float seconds) {
        return static_cast<int64_t>(std::floor(std::min(static_cast<double>(seconds) * kCodeRate, limit)));
    };
    int64_t first = start ? frame(*start) : 0;
    int64_t last = end && *end >= 0 ? frame(*end) : available;
    // The section starts and ends on an even frame, as the decoder's frame pairs do.
    first = first / 2 * 2;
    last = first + (last > first ? last - first : 0) / 2 * 2;
    if (last <= first)
        throw runtime::InvalidRequestError("ACE Music source_start and source_end leave an empty section of the source");
    return {first, last};
}

int64_t window_stable_end(int64_t committed_frames, int64_t window_start, int64_t window_end, int64_t max_overlap,
                          bool final) {
    const int64_t holdback = std::min(max_overlap, (window_end - window_start) / 2);
    const int64_t stable = final ? window_end : window_end - holdback;
    return std::max(stable, committed_frames);
}

int64_t crossfade_frames(int64_t pending_frames, int64_t window_frames) {
    return std::max<int64_t>(0, std::min(pending_frames, window_frames));
}

} // namespace engine::models::ace_music
