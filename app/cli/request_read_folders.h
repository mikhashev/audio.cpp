#pragma once

// The folders a server request may read. Each path a request names is
// canonicalized and must lie inside one of them; with no folders nothing is
// checked. Header-only because request.cpp is compiled into test targets that
// link no other app source.

#include "engine/framework/io/json.h"
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/session.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <cwctype>
#endif

namespace minitts::cli {

class RequestReadFolders {
public:
    RequestReadFolders() = default;

    // Throws std::runtime_error for a folder that is not an existing directory.
    explicit RequestReadFolders(const std::vector<std::filesystem::path> & folders) {
        for (const auto & folder : folders) {
            add(folder);
        }
    }

    void add(const std::filesystem::path & folder) {
        std::error_code error;
        const auto absolute = std::filesystem::absolute(folder, error);
        if (error || !std::filesystem::is_directory(absolute, error) || error) {
            throw std::runtime_error("read folder is not an existing directory: " + folder.string());
        }
        auto canonical = std::filesystem::canonical(absolute, error);
        if (error) {
            throw std::runtime_error("read folder cannot be resolved: " + folder.string());
        }
        folders_.push_back(std::move(canonical));
    }

    bool restricted() const { return !folders_.empty(); }

    const std::vector<std::filesystem::path> & folders() const { return folders_; }

    // Throws engine::runtime::InvalidRequestError naming `field` and never the
    // path, so a caller learns nothing about files outside the folders.
    void check(const std::filesystem::path & path, std::string_view field) const {
        if (restricted()) {
            check_path(path, field, true);
        }
    }

    // The value must be absolute: the model that opens it may resolve a relative
    // one against another directory than this check would.
    void check_option(const std::string & key, const std::string & value) const {
        if (!restricted()) {
            return;
        }
        const std::string field = "options." + key;
        const auto trimmed = trim(value);
        if (trimmed.empty()) {
            return;
        }
        if (!is_path_option(key)) {
            check_embedded_paths(trimmed, field);
            return;
        }
        // Ming's speaker_embedding_file may hold a JSON array of paths.
        if (trimmed.front() == '[') {
            std::optional<engine::io::json::Value> parsed;
            try {
                parsed = engine::io::json::parse(trimmed);
            } catch (const std::exception &) {
            }
            if (parsed && parsed->is_array()) {
                for (const auto & item : parsed->as_array()) {
                    if (!item.is_string()) {
                        refuse(field, "must hold file paths");
                    }
                    check_option(key, item.as_string());
                }
                return;
            }
        }
        // A model may read the value whole or split at commas (voice_samples):
        // both readings must stay inside. Read whole, a list is no single file
        // name, so a colon in it is not taken for a data stream.
        const auto pieces = comma_pieces(value);
        check_absolute(value, field, pieces.size() <= 1);
        if (pieces.size() > 1) {
            for (const auto & piece : pieces) {
                check_absolute(piece, field, true);
            }
        }
        // Drama 3's previous_takes_file holds JSON takes that may name audio_path/audio inside.
        if (option_base_name(key) == "previous_takes_file" && pieces.size() <= 1) {
            std::ifstream in(std::filesystem::path(trimmed), std::ios::binary);
            if (in) {
                std::ostringstream buffer;
                buffer << in.rdbuf();
                const auto file_trimmed = trim(buffer.str());
                if (!file_trimmed.empty()) {
                    check_embedded_paths(file_trimmed, field);
                }
            }
        }
    }

private:
    // A JSON option may name files inside it (multi_reference_cond's "audio",
    // Drama 3's "audio_path", Plapre pronunciations' "audio_file").
    void check_embedded_paths(const std::string & trimmed, std::string_view field) const {
        if (trimmed.front() != '[' && trimmed.front() != '{') {
            return;
        }
        std::optional<engine::io::json::Value> parsed;
        try {
            parsed = engine::io::json::parse(trimmed);
        } catch (const std::exception &) {
            return;
        }
        check_embedded_paths(*parsed, field);
    }

    void check_embedded_paths(const engine::io::json::Value & value, std::string_view field) const {
        if (value.is_array()) {
            for (const auto & item : value.as_array()) {
                check_embedded_paths(item, field);
            }
        } else if (value.is_object()) {
            for (const auto & [member, item] : value.as_object()) {
                if (item.is_string() && is_embedded_path_key(member)) {
                    check_absolute(item.as_string(), field, true);
                } else {
                    check_embedded_paths(item, field);
                }
            }
        }
    }

    static bool is_embedded_path_key(std::string_view key) {
        return key == "audio" || key == "path" || key == "file" || is_path_option(key);
    }

    void check_absolute(const std::string & value, std::string_view field, bool refuse_streams) const {
        const std::filesystem::path path(value);
        if (!path.is_absolute()) {
            refuse(field, "must be an absolute path inside a read folder");
        }
        check_path(path, field, refuse_streams);
    }

    void check_path(const std::filesystem::path & path, std::string_view field, bool refuse_streams) const {
        (void) refuse_streams;
        const auto native = path.native();
        if (native.find(static_cast<std::filesystem::path::value_type>(0)) != native.npos) {
            refuse(field, "is not a file path");
        }
        // \\server\share, \\?\, \\.\ and //host.
        if (native.size() >= 2 && is_separator(native[0]) && is_separator(native[1])) {
            refuse(field, "must be a local file path, not a network or device path");
        }
#if defined(_WIN32)
        for (size_t i = 0; refuse_streams && i < native.size(); ++i) {
            if (native[i] == L':' && !(i == 1 && std::iswalpha(native[0]))) {
                refuse(field, "must not name an alternate data stream");
            }
        }
        for (const auto & part : path) {
            if (is_reserved_device_name(part.native())) {
                refuse(field, "must not name a device");
            }
        }
#endif
        std::error_code error;
        const auto absolute = std::filesystem::absolute(path, error);
        if (error) {
            refuse_outside(field);
        }
        const auto canonical = std::filesystem::weakly_canonical(absolute, error);
        if (error) {
            refuse_outside(field);
        }
        for (const auto & folder : folders_) {
            if (lies_inside(canonical, folder)) {
                return;
            }
        }
        refuse_outside(field);
    }

public:
    // `configured(key, value)` is true for a value the server configuration
    // supplied (default_request_options, a voice preset); that one is not checked.
    void check_request_options(
        const engine::runtime::TaskRequest & request,
        const std::function<bool(const std::string &, const std::string &)> & configured = {}) const {
        if (!restricted()) {
            return;
        }
        for (const auto & [key, value] : request.options) {
            if (configured && configured(key, value)) {
                continue;
            }
            check_option(key, value);
        }
        for (const auto & [key, values] : request.option_arrays) {
            for (const auto & value : values) {
                check_option(key, value);
            }
        }
        // An artifact payload may be JSON naming files too (Drama 3 takes).
        // Check the first non-whitespace byte before copying a potentially large binary payload.
        for (size_t index = 0; index < request.input_artifacts.size(); ++index) {
            const auto & payload = request.input_artifacts[index].payload;
            const auto * bytes = reinterpret_cast<const unsigned char *>(payload.data());
            size_t pos = 0;
            while (pos < payload.size() && std::isspace(bytes[pos])) {
                ++pos;
            }
            if (pos >= payload.size() || (bytes[pos] != '{' && bytes[pos] != '[')) {
                continue;
            }
            const std::string text(reinterpret_cast<const char *>(bytes + pos), payload.size() - pos);
            check_embedded_paths(trim(text), "artifacts[" + std::to_string(index) + "].payload");
        }
    }

    static std::string_view option_base_name(std::string_view key) {
        if (const auto dot = key.rfind('.'); dot != std::string_view::npos) {
            return key.substr(dot + 1);
        }
        return key;
    }

    // A family prefix ("vibevoice.voice_samples") is ignored.
    static bool is_path_option(std::string_view key) {
        key = option_base_name(key);
        // Names the suffix rule catches whose spec type is a number. The server
        // cannot see spec types here: a model contract carries option keys only.
        static constexpr std::string_view kNotPaths[] = {"max_active_paths"};
        if (std::find(std::begin(kNotPaths), std::end(kNotPaths), key) != std::end(kNotPaths)) {
            return false;
        }
        static constexpr std::string_view kSuffixes[] = {
            "_file", "_files", "_path", "_paths", "_dir", "_dirs", "_root", "_gguf", "_lora", "_library",
        };
        for (const auto suffix : kSuffixes) {
            if (key.size() >= suffix.size() && key.substr(key.size() - suffix.size()) == suffix) {
                return true;
            }
        }
        static constexpr std::string_view kNames[] = {
            "source_audio", "target_voice", "prosody_ref", "style_ref", "voice_ref", "reference_audio",
            "continuation_audio", "voice_samples", "speaker_probabilities", "lora", "g2p_dict",
            "ref_image", "video", "semantic_prefix_audio",
        };
        return std::find(std::begin(kNames), std::end(kNames), key) != std::end(kNames);
    }

private:
    static bool is_separator(std::filesystem::path::value_type c) {
        return c == '/' || c == '\\';
    }

    [[noreturn]] static void refuse(std::string_view field, std::string_view why) {
        throw engine::runtime::InvalidRequestError(std::string(field) + " " + std::string(why));
    }

    [[noreturn]] static void refuse_outside(std::string_view field) {
        refuse(field, "names a file outside the folders this server may read");
    }

    static bool same_component(const std::filesystem::path & a, const std::filesystem::path & b) {
#if defined(_WIN32)
        const auto & x = a.native();
        const auto & y = b.native();
        return x.size() == y.size() &&
            std::equal(x.begin(), x.end(), y.begin(), [](wchar_t l, wchar_t r) {
                return std::towlower(l) == std::towlower(r);
            });
#else
        return a == b;
#endif
    }

    // Component by component, so C:/a/dpc does not contain C:/a/dpc-evil.
    static bool lies_inside(const std::filesystem::path & path, const std::filesystem::path & folder) {
        auto p = path.begin();
        for (auto f = folder.begin(); f != folder.end(); ++f) {
            if (f->empty()) {
                continue;
            }
            while (p != path.end() && p->empty()) {
                ++p;
            }
            if (p == path.end() || !same_component(*p, *f)) {
                return false;
            }
            ++p;
        }
        return true;
    }

#if defined(_WIN32)
    // Windows opens these as devices whatever the extension or trailing dots.
    static bool is_reserved_device_name(const std::wstring & part) {
        std::wstring stem = part.substr(0, part.find(L'.'));
        while (!stem.empty() && (stem.back() == L' ' || stem.back() == L'.')) {
            stem.pop_back();
        }
        for (auto & c : stem) {
            c = static_cast<wchar_t>(std::towupper(c));
        }
        if (stem == L"CON" || stem == L"PRN" || stem == L"AUX" || stem == L"NUL" || stem == L"CONIN$" ||
            stem == L"CONOUT$") {
            return true;
        }
        // Superscript one, two and three count as digits here.
        const wchar_t digit = stem.size() == 4 ? stem[3] : L'\0';
        return stem.size() == 4 && (stem.compare(0, 3, L"COM") == 0 || stem.compare(0, 3, L"LPT") == 0) &&
            ((digit >= L'0' && digit <= L'9') || digit == L'\u00B9' || digit == L'\u00B2' || digit == L'\u00B3');
    }
#endif

    static std::string trim(std::string_view text) {
        const auto first = text.find_first_not_of(" \t\r\n");
        if (first == std::string_view::npos) {
            return {};
        }
        const auto last = text.find_last_not_of(" \t\r\n");
        return std::string(text.substr(first, last - first + 1));
    }

    static std::vector<std::string> comma_pieces(const std::string & value) {
        std::vector<std::string> out;
        size_t start = 0;
        while (true) {
            const auto end = value.find(',', start);
            auto piece = trim(std::string_view(value).substr(
                start, end == std::string::npos ? std::string::npos : end - start));
            if (!piece.empty()) {
                out.push_back(std::move(piece));
            }
            if (end == std::string::npos) {
                return out;
            }
            start = end + 1;
        }
    }

    std::vector<std::filesystem::path> folders_;
};

}  // namespace minitts::cli
