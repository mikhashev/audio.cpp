// Server api_key: Bearer key, Origin and Content-Type checks on both runtimes.
#include "config.h"
#include "parallel_runtime.h"
#include "request_guard.h"
#include "runtime.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

namespace srv = minitts::server;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

srv::HttpRequest request(
    const std::string & method,
    const std::string & path,
    std::initializer_list<std::pair<const std::string, std::string>> headers = {},
    const std::string & body = "") {
    srv::HttpRequest req;
    req.method = method;
    req.path = path;
    req.headers.insert(headers.begin(), headers.end());
    req.body = body;
    return req;
}

void require_status(const srv::HttpResponse & res, int status, const std::string & what) {
    require(res.status == status,
            what + ": expected " + std::to_string(status) + ", got " + std::to_string(res.status) + " " + res.body);
}

void require_error_shape(const srv::HttpResponse & res, const std::string & type, const std::string & what) {
    require(res.content_type == "application/json" &&
                res.body.find("\"error\":{\"message\":") != std::string::npos &&
                res.body.find("\"type\":\"" + type + "\"") != std::string::npos,
            what + ": unexpected error body " + res.body);
}

// Reached the route: not turned away by the guard. A route that then rejects the
// dummy body by throwing has also passed it.
template <typename State>
void require_passes(State & state, const srv::HttpRequest & req, const std::string & what) {
    try {
        const auto res = state.handle(req);
        require(res.status != 401 && res.status != 403 && res.status != 415,
                what + ": the guard refused it with " + std::to_string(res.status) + " " + res.body);
    } catch (const std::runtime_error &) {
    }
}

constexpr const char * kKey = "k3y-with_symbols.~!";
const std::string kAuth = std::string("Bearer ") + kKey;

srv::ServerConfig make_config(const std::string & api_key, const std::string & cors = "") {
    srv::ServerConfig config;
    config.backend = engine::core::BackendType::Cpu;
    config.ui_enabled = false;
    config.api_key = api_key;
    config.cors_origins = cors;
    return config;
}

template <typename State>
void verify_no_key(const std::string & label) {
    State state(make_config(""), std::filesystem::current_path());
    // Unchanged: no credentials, a page Origin and text/plain all still reach the routes.
    require_status(state.handle(request("GET", "/v1/models")), 200, label + " no key GET /v1/models");
    require_status(
        state.handle(request("POST", "/v1/tasks/unload_all_models", {{"origin", "https://evil.example"}})),
        200, label + " no key unload_all_models with Origin");
    require_passes(state, request("POST", "/v1/tasks/unload_models", {{"content-type", "text/plain"}}, "{}"), label + " no key text/plain");
    // A key header sent to a server with no key is ignored.
    require_status(
        state.handle(request("GET", "/v1/models", {{"authorization", "Bearer anything"}})),
        200, label + " no key with stray header");
}

template <typename State>
void verify_key(const std::string & label) {
    State state(make_config(kKey), std::filesystem::current_path());
    const auto json = std::make_pair(std::string("content-type"), std::string("application/json"));
    const auto auth = std::make_pair(std::string("authorization"), kAuth);

    // /health stays open, with or without credentials or an Origin.
    require_status(state.handle(request("GET", "/health")), 200, label + " /health open");
    require_status(
        state.handle(request("GET", "/health", {{"origin", "https://evil.example"}})),
        200, label + " /health open with Origin");

    // 401: no header, wrong key, wrong scheme, near misses.
    {
        const auto res = state.handle(request("GET", "/v1/models"));
        require_status(res, 401, label + " no header");
        require_error_shape(res, "authentication_error", label + " 401 shape");
        const auto challenge = res.headers.find("WWW-Authenticate");
        require(challenge != res.headers.end() && challenge->second == "Bearer", label + " missing challenge");
    }
    for (const std::string & value : {
             std::string("Bearer wrong"), std::string("Bearer "), std::string("Bearer"),
             std::string(kKey), std::string("Basic ") + kKey, std::string("Bearer ") + kKey + "x",
             std::string("Bearer ") + std::string(kKey).substr(1), std::string("Bearerx ") + kKey}) {
        require_status(
            state.handle(request("GET", "/v1/models", {{"authorization", value}})),
            401, label + " rejected '" + value + "'");
    }
    // The key protects every route, not only the model-listing ones.
    for (const std::string & path : {"/v1/tasks/run", "/v1/tasks/unload_all_models", "/v1/models/load", "/", "/openapi.json"}) {
        require_status(state.handle(request(path == "/" || path == "/openapi.json" ? "GET" : "POST", path, {json})),
                       401, label + " unauthenticated " + path);
    }

    // 200 with the right key, in either scheme spelling and with surrounding blanks.
    require_status(state.handle(request("GET", "/v1/models", {auth})), 200, label + " right key");
    require_status(
        state.handle(request("GET", "/v1/models", {{"authorization", std::string("bearer ") + kKey}})),
        200, label + " lowercase scheme");
    require_status(
        state.handle(request("GET", "/v1/models", {{"authorization", std::string("Bearer  ") + kKey + " "}})),
        200, label + " blanks around key");

    // 403: a page Origin is refused first, even with the right key; an empty Origin is not an Origin.
    {
        const auto res = state.handle(request("POST", "/v1/tasks/unload_all_models", {auth, json, {"origin", "https://evil.example"}}));
        require_status(res, 403, label + " Origin with right key");
        require_error_shape(res, "forbidden", label + " 403 shape");
        require_status(
            state.handle(request("GET", "/v1/models", {{"origin", "null"}, auth})),
            403, label + " Origin: null");
        require_status(
            state.handle(request("GET", "/v1/models", {{"origin", "https://evil.example"}})),
            403, label + " Origin without key");
        require_status(
            state.handle(request("GET", "/v1/models", {{"origin", ""}, auth})),
            200, label + " empty Origin");
    }

    // 415: JSON POST routes need application/json; auth is checked before the type.
    {
        const std::string path = "/v1/tasks/unload_models";
        for (const std::string & type : {"text/plain", "application/x-www-form-urlencoded", "multipart/form-data; boundary=x", "application/jsonx", ""}) {
            srv::HttpRequest req = request("POST", path, {auth}, "{}");
            if (!type.empty()) {
                req.headers["content-type"] = type;
            }
            const auto res = state.handle(req);
            require_status(res, 415, label + " type '" + type + "'");
            require_error_shape(res, "invalid_request_error", label + " 415 shape");
        }
        require_status(
            state.handle(request("POST", path, {{"authorization", "Bearer wrong"}, {"content-type", "text/plain"}}, "{}")),
            401, label + " wrong key beats wrong type");
        for (const std::string & type : {"application/json", "Application/JSON", "application/json; charset=utf-8", " application/json ", "application/vnd.api+json"}) {
            require_passes(state, request("POST", path, {auth, {"content-type", type}}, "{}"), label + " accepted type '" + type + "'");
        }
        // No body: nothing to type, so a bodyless POST needs the key only.
        require_status(state.handle(request("POST", "/v1/tasks/unload_all_models", {auth})), 200, label + " bodyless POST");
        // Multipart only where the route takes an upload; raw-body routes are exempt.
        require_status(
            state.handle(request("POST", "/v1/tasks/run", {auth, {"content-type", "multipart/form-data; boundary=x"}}, "x")),
            415, label + " multipart on a JSON route");
        require_passes(state, request("POST", "/v1/audio/transcriptions", {auth, {"content-type", "multipart/form-data; boundary=x"}}, "x"), label + " multipart upload route");
        require_status(
            state.handle(request("POST", "/v1/audio/transcriptions", {auth, {"content-type", "text/plain"}}, "x")),
            415, label + " text/plain on an upload route");
        require_passes(state, request("POST", "/v1/ui/upload", {auth, {"content-type", "application/octet-stream"}}, "x"), label + " raw upload route");
    }

    // The OPTIONS preflight carries no credentials and runs nothing.
    require_passes(state, request("OPTIONS", "/v1/models", {{"origin", "https://evil.example"}}), label + " OPTIONS");
}

template <typename State>
void verify_key_with_cors(const std::string & label) {
    State state(make_config(kKey, "http://localhost:3000"), std::filesystem::current_path());
    const auto auth = std::make_pair(std::string("authorization"), kAuth);
    // A listed origin is let through the Origin check but still needs the key.
    require_status(
        state.handle(request("GET", "/v1/models", {{"origin", "http://localhost:3000"}})),
        401, label + " listed origin without key");
    const auto ok = state.handle(request("GET", "/v1/models", {{"origin", "http://localhost:3000"}, auth}));
    require_status(ok, 200, label + " listed origin with key");
    require(ok.headers.find("Access-Control-Allow-Origin") != ok.headers.end(), label + " listed origin lost CORS header");
    require_status(
        state.handle(request("GET", "/v1/models", {{"origin", "http://localhost:3001"}, auth})),
        403, label + " unlisted origin with key");
}

void test_primitives() {
    require(srv::constant_time_equals("abc", "abc"), "equal strings");
    require(!srv::constant_time_equals("abc", "abd"), "last byte differs");
    require(!srv::constant_time_equals("abc", "ab"), "prefix");
    require(!srv::constant_time_equals("", "a"), "empty vs one");
    require(srv::constant_time_equals("", ""), "both empty");
    srv::validate_api_key("");
    srv::validate_api_key(kKey);
    for (const std::string & bad : {"has space", "tab\tkey", "new\nline", "caf\xc3\xa9", "del\x7f"}) {
        bool threw = false;
        try {
            srv::validate_api_key(bad);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, "validate_api_key accepted a key it could not send as a header value");
    }
}

void test_json_config() {
    const auto suffix = std::to_string(
        std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
    const auto load = [&](const std::string & tag, const std::string & fields) {
        const auto path = std::filesystem::temp_directory_path() / ("audiocpp-apikey-" + tag + "-" + suffix + ".json");
        {
            std::ofstream out(path);
            out << "{\"backend\":\"cpu\",\"ui\":false,\"ui_management\":true," << fields << "\"models\":[]}\n";
        }
        std::error_code ec;
        try {
            auto cfg = srv::load_server_config(path);
            std::filesystem::remove(path, ec);
            return cfg;
        } catch (...) {
            std::filesystem::remove(path, ec);
            throw;
        }
    };
    require(load("none", "").api_key.empty(), "config without api_key must leave the server open");
    require(load("empty", "\"api_key\":\"\",").api_key.empty(), "empty api_key must leave the server open");
    require(load("set", "\"api_key\":\"abc123\",").api_key == "abc123", "api_key was not read");
    bool threw = false;
    try {
        (void) load("space", "\"api_key\":\"a b\",");
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "api_key with a space must be rejected");
    threw = false;
    try {
        (void) load("type", "\"api_key\":123,");
    } catch (const std::exception &) {
        threw = true;
    }
    require(threw, "a non-string api_key must be rejected");
}

}  // namespace

int main() {
    try {
        test_primitives();
        test_json_config();
        verify_no_key<srv::ServerState>("serial");
        verify_no_key<srv::ParallelServerState>("parallel");
        verify_key<srv::ServerState>("serial");
        verify_key<srv::ParallelServerState>("parallel");
        verify_key_with_cors<srv::ServerState>("serial");
        verify_key_with_cors<srv::ParallelServerState>("parallel");
        std::cout << "server api_key tests passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "server_api_key_test failed: " << ex.what() << "\n";
        return 1;
    }
}
