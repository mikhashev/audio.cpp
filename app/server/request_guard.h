#pragma once

#include "config.h"
#include "http.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

namespace minitts::server {

namespace request_guard_detail {

inline std::string lower_ascii(std::string_view value) {
    std::string out(value);
    std::transform(out.begin(), out.end(), out.begin(), [](unsigned char ch) {
        return static_cast<char>(std::tolower(ch));
    });
    return out;
}

// ASCII case-insensitive equality of `value` and the lower-case `lower`; allocates nothing.
inline bool equals_lower_ascii(std::string_view value, std::string_view lower) noexcept {
    if (value.size() != lower.size()) {
        return false;
    }
    for (size_t i = 0; i < value.size(); ++i) {
        const unsigned char ch = static_cast<unsigned char>(value[i]);
        if ((ch >= 'A' && ch <= 'Z' ? ch + ('a' - 'A') : ch) != static_cast<unsigned char>(lower[i])) {
            return false;
        }
    }
    return true;
}

inline std::string_view trim_ascii(std::string_view value) noexcept {
    while (!value.empty() && (value.front() == ' ' || value.front() == '\t')) {
        value.remove_prefix(1);
    }
    while (!value.empty() && (value.back() == ' ' || value.back() == '\t')) {
        value.remove_suffix(1);
    }
    return value;
}

inline const std::string * header(const HttpRequest & request, const char * name) {
    const auto it = request.headers.find(name);
    return it == request.headers.end() ? nullptr : &it->second;
}

// Routes whose body is raw bytes, not JSON.
inline bool body_is_raw(std::string_view path) noexcept {
    return path == "/v1/audio/speech/live" ||
           path == "/v1/audio/transcriptions/live" ||
           path == "/v1/audio/transcriptions/live/details" ||
           path == "/v1/ui/upload";
}

// Routes that take either a JSON body or a multipart upload.
inline bool body_may_be_multipart(std::string_view path) noexcept {
    return path == "/v1/audio/transcriptions" ||
           path == "/v1/audio/transcriptions/details" ||
           path == "/v1/batches/transcriptions" ||
           path == "/v1/audio/alignments";
}

inline bool is_json_media_type(std::string_view media_type) noexcept {
    return media_type == "application/json" ||
           (media_type.size() > 5 && media_type.substr(media_type.size() - 5) == "+json");
}

}  // namespace request_guard_detail

// No early exit on the first differing byte; the length is not hidden. The
// accumulator is volatile so that an optimiser cannot see that a nonzero
// difference stays nonzero and leave the loop early.
inline bool constant_time_equals(std::string_view a, std::string_view b) noexcept {
    volatile size_t diff = a.size() ^ b.size();
    const size_t n = std::max(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const unsigned char ca = i < a.size() ? static_cast<unsigned char>(a[i]) : 0;
        const unsigned char cb = i < b.size() ? static_cast<unsigned char>(b[i]) : 0;
        diff = diff | static_cast<size_t>(ca ^ cb);
    }
    return diff == 0;
}

// The value after --api-key: a key must follow the flag. `--api-key` last on the
// command line, or followed by another flag or an empty word, would otherwise
// start a server with no authentication at all; refuse it instead.
inline std::string api_key_argument(const std::optional<std::string> & value) {
    if (!value.has_value() || value->empty() || value->rfind("--", 0) == 0) {
        throw std::runtime_error("--api-key requires a non-empty key");
    }
    return *value;
}

// `Authorization: Bearer <api_key>`; the scheme is case-insensitive (RFC 9110 11.1).
// Not noexcept: looking the header up builds a key string, which can throw.
inline bool bearer_matches(const HttpRequest & request, std::string_view api_key) {
    const std::string * value = request_guard_detail::header(request, "authorization");
    if (value == nullptr) {
        return false;
    }
    const std::string_view text = request_guard_detail::trim_ascii(*value);
    constexpr std::string_view scheme = "bearer";
    if (text.size() <= scheme.size() ||
        !request_guard_detail::equals_lower_ascii(text.substr(0, scheme.size()), scheme)) {
        return false;
    }
    const std::string_view rest = text.substr(scheme.size());
    if (rest.front() != ' ' && rest.front() != '\t') {
        return false;
    }
    return constant_time_equals(request_guard_detail::trim_ascii(rest), api_key);
}

// Guard for a server started with --api-key / "api_key"; with no key it does nothing.
// GET /health and an OPTIONS preflight that the server answers itself (a listed
// CORS origin, or the UI on; no credentials, runs nothing) pass. Any other OPTIONS
// is answered 405 here and never reaches a frontend or an extra route. Every
// other request needs, in this order: no Origin header unless `origin_allowed` (a
// browser page; 403), the bearer key (401), and on a POST with a body a JSON
// Content-Type (415). Returns the refusing response, or nullopt to proceed.
inline std::optional<HttpResponse> check_request_guard(
    const ServerConfig & config,
    const HttpRequest & request,
    bool origin_allowed) {
    if (config.api_key.empty()) {
        return std::nullopt;
    }
    if (request.method == "GET" && request.path == "/health") {
        return std::nullopt;
    }
    if (request.method == "OPTIONS") {
        // The dispatcher answers a preflight itself when origin_allowed or the UI is on.
        if (origin_allowed || config.ui_enabled) {
            return std::nullopt;
        }
        auto response = error_response(
            405, "OPTIONS is not served; no CORS origin is configured", "invalid_request_error");
        response.headers["Allow"] = "GET, POST";
        return response;
    }

    const std::string * origin = request_guard_detail::header(request, "origin");
    if (origin != nullptr && !origin->empty() && !origin_allowed) {
        return error_response(
            403,
            "requests that carry an Origin header (web pages) are refused while api_key is set",
            "forbidden");
    }

    if (!bearer_matches(request, config.api_key)) {
        auto response = error_response(
            401,
            "missing or invalid API key; send Authorization: Bearer <api_key>",
            "authentication_error");
        response.headers["WWW-Authenticate"] = "Bearer";
        return response;
    }

    if (request.method == "POST" && (!request.body.empty() || request.body_stream != nullptr) &&
        !request_guard_detail::body_is_raw(request.path)) {
        const std::string * type = request_guard_detail::header(request, "content-type");
        std::string media;
        if (type != nullptr) {
            const std::string lowered = request_guard_detail::lower_ascii(*type);
            media = std::string(request_guard_detail::trim_ascii(
                std::string_view(lowered).substr(0, lowered.find(';'))));
        }
        const bool multipart_ok = request_guard_detail::body_may_be_multipart(request.path);
        if (!request_guard_detail::is_json_media_type(media) &&
            !(multipart_ok && media == "multipart/form-data")) {
            return error_response(
                415,
                multipart_ok ? "Content-Type must be application/json or multipart/form-data"
                             : "Content-Type must be application/json",
                "invalid_request_error");
        }
    }
    return std::nullopt;
}

}  // namespace minitts::server
