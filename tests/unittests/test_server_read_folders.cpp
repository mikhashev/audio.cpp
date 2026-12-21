// Server read folders: which request paths a server started with --read-folder reads.
#include "config.h"
#include "parallel_runtime.h"
#include "runtime.h"

#include "../cli/request_read_folders.h"
#include "../common/base64.h"
#include "server_protocol.h"

#include <cctype>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
namespace srv = minitts::server;
using minitts::cli::RequestReadFolders;

void require(bool condition, const std::string & message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void write_file(const fs::path & path, const std::string & content) {
    std::ofstream out(path, std::ios::binary);
    out << content;
    require(static_cast<bool>(out), "could not write " + path.string());
}

// Forward slashes, as a JSON body would carry them.
std::string slashed(const fs::path & path) {
    return path.generic_string();
}

std::string json_string(const std::string & text) {
    std::string out = "\"";
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
        }
        out.push_back(c);
    }
    return out + "\"";
}

struct Tree {
    fs::path root;
    fs::path dpc;
    fs::path dpc_evil;
    fs::path other;
    fs::path outside_dir;
    fs::path inside;
    fs::path secret;
    fs::path other_file;
    fs::path outside;

    Tree() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        root = fs::temp_directory_path() / ("audiocpp-read-folders-" + std::to_string(stamp));
        dpc = root / "dpc";
        dpc_evil = root / "dpc-evil";
        other = root / "other";
        outside_dir = root / "outside";
        for (const auto & dir : {dpc / "sub", dpc_evil, other, outside_dir}) {
            fs::create_directories(dir);
        }
        inside = dpc / "in.bin";
        secret = dpc_evil / "secret.bin";
        other_file = other / "b.bin";
        outside = root / "outside.bin";
        for (const auto & file : {inside, secret, other_file, outside, outside_dir / "x.bin"}) {
            write_file(file, "hello");
        }
    }
    ~Tree() {
        std::error_code error;
        fs::remove_all(root, error);
    }
};

// A refusal is an InvalidRequestError whose message names the field and holds no
// part of the path.
void require_refused(const RequestReadFolders & folders, const fs::path & path, const std::string & what) {
    try {
        folders.check(path, "field");
    } catch (const engine::runtime::InvalidRequestError & error) {
        const std::string message = error.what();
        require(message.rfind("field ", 0) == 0, what + ": message does not name the field: " + message);
        require(message.find("audiocpp-read-folders") == std::string::npos &&
                    message.find(".bin") == std::string::npos,
                what + ": message echoes the path: " + message);
        return;
    }
    throw std::runtime_error(what + ": allowed " + path.string());
}

void require_allowed(const RequestReadFolders & folders, const fs::path & path, const std::string & what) {
    try {
        folders.check(path, "field");
    } catch (const std::exception & error) {
        throw std::runtime_error(what + ": refused " + path.string() + ": " + error.what());
    }
}

void require_option_refused(const RequestReadFolders & folders, const std::string & key, const std::string & value,
                            const std::string & what) {
    try {
        folders.check_option(key, value);
    } catch (const engine::runtime::InvalidRequestError & error) {
        const std::string message = error.what();
        require(message.find("options." + key) != std::string::npos, what + ": message misses the key: " + message);
        return;
    }
    throw std::runtime_error(what + ": option allowed: " + key + "=" + value);
}

void test_folders(const Tree & tree) {
    const RequestReadFolders none;
    require(!none.restricted(), "no folders is unrestricted");
    require_allowed(none, tree.outside, "no folders: any file");
    require_allowed(none, "\\\\server\\share\\x.wav", "no folders: even a share");

    const RequestReadFolders one({tree.dpc});
    require(one.restricted() && one.folders().size() == 1, "one folder");
    require_allowed(one, tree.inside, "inside");
    require_allowed(one, tree.dpc / "missing.bin", "inside, not yet existing");
    require_allowed(one, tree.dpc / "sub" / ".." / "in.bin", "inside through ..");
    require_allowed(one, fs::path(slashed(tree.inside)), "inside with forward slashes");
    require_refused(one, tree.dpc / ".." / "outside.bin", ".. escape");
    require_refused(one, tree.dpc / "sub" / ".." / ".." / "dpc-evil" / "secret.bin", "nested .. escape");
    require_refused(one, tree.dpc / "missing" / ".." / ".." / "outside.bin", ".. escape through a missing folder");
    require_refused(one, tree.secret, "sibling folder with a common prefix");
    require_refused(one, fs::path(tree.dpc.string() + "-evil") / "secret.bin", "common prefix spelled as a string");
    require_refused(one, tree.root, "the parent folder");
    require_refused(one, tree.outside, "a file beside the folder");

    // Network and device paths, even ones that would land inside the folder.
    for (const std::string & path : {
             std::string("\\\\server\\share\\in.bin"),
             std::string("//server/share/in.bin"),
             "\\\\?\\" + tree.inside.string(),
             "\\\\.\\" + tree.inside.string(),
             "//?/" + slashed(tree.inside),
             std::string("\\\\.\\PhysicalDrive0")}) {
        require_refused(one, path, "network or device path");
    }
#if defined(_WIN32)
    require_refused(one, tree.inside.string() + ":secret", "alternate data stream");
    require_refused(one, tree.inside.string() + "::$DATA", "default data stream");
    for (const char * device : {"NUL", "con.txt", "COM1", "lpt9.wav", "AUX .wav", "CONOUT$"}) {
        require_refused(one, tree.dpc / device, std::string("device name ") + device);
    }
    for (const wchar_t * device : {L"COM\u00B9", L"com\u00B2.wav", L"LPT\u00B3", L"lpt\u00B9.txt"}) {
        require_refused(one, tree.dpc / device, "device name with a superscript digit");
    }
    require_allowed(one, tree.dpc / L"COM\u00B4", "COM with another superscript is a file");
    // NTFS compares names without case.
    std::string upper = tree.inside.string();
    for (auto & c : upper) {
        c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    require_allowed(one, upper, "inside, other case");
#endif

    const RequestReadFolders two({tree.dpc, tree.other});
    require_allowed(two, tree.inside, "two folders: first");
    require_allowed(two, tree.other_file, "two folders: second");
    require_refused(two, tree.secret, "two folders: neither");
    require_refused(two, tree.outside, "two folders: outside both");

    // A link inside the folder that points out of it is followed.
    std::error_code link_error;
    fs::create_directory_symlink(tree.outside_dir, tree.dpc / "link", link_error);
    if (!link_error) {
        require_refused(one, tree.dpc / "link" / "x.bin", "symlink out of the folder");
        std::cout << "symlink escape refused\n";
    } else {
        std::cout << "symlink escape skipped: cannot create a symlink here (" << link_error.message() << ")\n";
    }
#if defined(_WIN32)
    // A junction needs no privilege, so any local user can plant one.
    const auto junction = tree.dpc / "junction";
    const std::string mklink = "mklink /J \"" + junction.string() + "\" \"" + tree.outside_dir.string() + "\" >NUL";
    if (std::system(mklink.c_str()) == 0 && fs::exists(junction / "x.bin")) {
        require_refused(one, junction / "x.bin", "junction out of the folder");
        std::cout << "junction escape refused\n";
    } else {
        std::cout << "junction escape skipped: mklink /J failed\n";
    }
#endif

#if defined(_WIN32)
    // A voice-library name with a colon would open an alternate data stream.
    write_file(tree.dpc / "x.wav", "RIFF");
    { std::ofstream(tree.dpc / "x.wav:ads.wav") << "stream"; }
    require(srv::resolve_voice_library_wav(tree.dpc, "x").has_value(), "voice library resolves a plain name");
    require(!srv::resolve_voice_library_wav(tree.dpc, "x.wav:ads").has_value(),
            "voice library name with a colon is refused");
#endif

    bool threw = false;
    try {
        RequestReadFolders missing({tree.root / "missing"});
    } catch (const std::runtime_error &) {
        threw = true;
    }
    require(threw, "a missing read folder is refused at start");
}

void test_options(const Tree & tree) {
    for (const char * key : {"noise_file", "source_audio", "target_voice", "prosody_ref", "style_ref",
                             "semantic_prefix_file", "yue2.semantic_prefix_file", "vibevoice.voice_samples",
                             "reference_audio", "speaker_embedding_path", "vad_model_path", "lora", "yue2.ar_lora",
                             "export_voice_state_file", "voice_ref", "semantic_prefix_audio",
                             "yue2.semantic_prefix_audio"}) {
        require(RequestReadFolders::is_path_option(key), std::string("path option ") + key);
    }
    for (const char * key : {"text", "voice", "language", "seed", "reference_text", "lyrics", "abc",
                             "max_active_paths", "sherpa_kws.max_active_paths"}) {
        require(!RequestReadFolders::is_path_option(key), std::string("not a path option ") + key);
    }

    const RequestReadFolders none;
    none.check_option("noise_file", "relative.bin");
    none.check_option("noise_file", slashed(tree.outside));

    const RequestReadFolders one({tree.dpc});
    one.check_option("noise_file", slashed(tree.inside));
    one.check_option("noise_file", "");
    one.check_option("text", slashed(tree.outside));
    require_option_refused(one, "noise_file", slashed(tree.outside), "option outside");
    require_option_refused(one, "noise_file", "in.bin", "relative option");
    require_option_refused(one, "yue2.semantic_prefix_file", slashed(tree.dpc) + "/../outside.bin", "option .. escape");
    one.check_option("voice_samples", slashed(tree.inside) + ", " + slashed(tree.dpc / "missing.bin"));
    require_option_refused(one, "voice_samples", slashed(tree.inside) + "," + slashed(tree.outside), "comma list");
    require_option_refused(one, "voice_samples", slashed(tree.inside) + ",in.bin", "comma list, relative piece");
    one.check_option("speaker_embedding_file", "[" + json_string(slashed(tree.inside)) + "]");
    // sherpa_kws max_active_paths is an int that the _paths suffix would take for a path.
    one.check_option("max_active_paths", "4");

    // semantic_prefix_audio escaped the name rule before (YuE2 opens it as a WAV).
    one.check_option("semantic_prefix_audio", slashed(tree.inside));
    require_option_refused(one, "semantic_prefix_audio", slashed(tree.outside), "semantic_prefix_audio outside");
    require_option_refused(one, "semantic_prefix_audio", "in.bin", "semantic_prefix_audio relative");
    // Files named inside a JSON option: multi_reference_cond "audio", Drama 3
    // "audio_path", Plapre pronunciations "audio_file".
    const auto reference = [&](const char * member, const fs::path & path) {
        return "[{" + json_string(member) + ":" + json_string(slashed(path)) + ",\"text\":\"hi\"}]";
    };
    for (const auto & [key, member] : std::vector<std::pair<const char *, const char *>>{
             {"multi_reference_cond", "audio"}, {"references", "audio_path"}, {"previous_takes", "audio"},
             {"pronunciations", "audio_file"}}) {
        one.check_option(key, reference(member, tree.inside));
        require_option_refused(one, key, reference(member, tree.outside), std::string(key) + " naming a file outside");
    }
    one.check_option("multi_reference_cond", "[{\"text\":" + json_string(slashed(tree.outside)) + "}]");
    one.check_option("prompt", "[not json " + slashed(tree.outside));
    require_option_refused(one, "speaker_embedding_file",
                           "[" + json_string(slashed(tree.inside)) + "," + json_string(slashed(tree.outside)) + "]",
                           "JSON array");

    // Drama 3 previous_takes_file: file lies inside the read folder, its JSON content names audio_path.
    const auto takes_outside = tree.dpc / "takes_outside.json";
    const auto takes_inside = tree.dpc / "takes_inside.json";
    write_file(takes_outside, "[{\"text\":\"hi\",\"audio_path\":" + json_string(slashed(tree.outside)) + "}]");
    write_file(takes_inside, "[{\"text\":\"hi\",\"audio_path\":" + json_string(slashed(tree.inside)) + "}]");
    one.check_option("previous_takes_file", slashed(takes_inside));
    require_option_refused(one, "previous_takes_file", slashed(takes_outside), "previous_takes_file naming outside");
    require_option_refused(one, "fish_drama3.previous_takes_file", slashed(takes_outside),
                           "fish_drama3.previous_takes_file naming outside");

    engine::runtime::TaskRequest request;
    // Non-JSON binary artifact payload is skipped before copying to a string.
    engine::runtime::VoiceArtifact binary;
    binary.id = "bin";
    binary.kind = engine::runtime::ArtifactKind::Custom;
    binary.payload = {std::byte{0x52}, std::byte{0x49}, std::byte{0x46}, std::byte{0x46},
                      std::byte{0x00}, std::byte{0x01}};
    request.input_artifacts.push_back(std::move(binary));
    one.check_request_options(request);
    request.input_artifacts.clear();
    request.options["noise_file"] = slashed(tree.outside);
    bool refused = false;
    try {
        one.check_request_options(request);
    } catch (const engine::runtime::InvalidRequestError &) {
        refused = true;
    }
    require(refused, "check_request_options refuses an option outside");
    one.check_request_options(request, [](const std::string & key, const std::string &) { return key == "noise_file"; });
    request.options.clear();
    request.option_arrays["speaker_embedding_file"] = {slashed(tree.inside), slashed(tree.outside)};
    refused = false;
    try {
        one.check_request_options(request);
    } catch (const engine::runtime::InvalidRequestError &) {
        refused = true;
    }
    require(refused, "check_request_options refuses an option array entry outside");
}

void test_config(const Tree & tree) {
    const auto config_path = tree.root / "server.json";
    write_file(config_path, "{\"ui_management\": true, \"models\": [], \"read_folders\": [\"dpc\", " +
                                json_string(slashed(tree.other)) + "]}");
    const auto config = srv::parse_server_config(config_path);
    require(config.read_folders.size() == 2, "config read_folders: two entries");
    require(config.read_folders[0] == tree.root / "dpc", "config read_folders: relative to the config file");
    require(config.read_folders[1] == fs::path(slashed(tree.other)), "config read_folders: absolute kept");
    require(srv::read_folders_notice(config).find("limited to 2 read folders") != std::string::npos,
            "notice names the folders");

    for (const std::string & bad : {std::string("\"dpc\""), std::string("[1]"), std::string("[\"\"]"), std::string("[]")}) {
        write_file(config_path, "{\"ui_management\": true, \"models\": [], \"read_folders\": " + bad + "}");
        bool threw = false;
        try {
            (void) srv::parse_server_config(config_path);
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, "config read_folders " + bad + " is refused");
    }
    write_file(config_path, "{\"ui_management\": true, \"models\": []}");
    const auto open = srv::parse_server_config(config_path);
    require(open.read_folders.empty(), "no read_folders key");
    require(srv::read_folders_notice(open).rfind("WARNING", 0) == 0, "no read folders warns");

    std::vector<std::string> args = {"audiocpp_server", "--read-folder", "a", "--port", "1", "--read-folder", "b"};
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    const auto folders = srv::read_folder_arguments(static_cast<int>(argv.size()), argv.data());
    require(folders.size() == 2 && folders[0] == "a" && folders[1] == "b", "--read-folder is repeatable");
    for (std::vector<std::string> bad : {std::vector<std::string>{"audiocpp_server", "--read-folder"},
                                         std::vector<std::string>{"audiocpp_server", "--read-folder", "--port", "1"},
                                         std::vector<std::string>{"audiocpp_server", "--read-folder", ""}}) {
        std::vector<char *> bad_argv;
        for (auto & arg : bad) {
            bad_argv.push_back(arg.data());
        }
        bool threw = false;
        try {
            (void) srv::read_folder_arguments(static_cast<int>(bad_argv.size()), bad_argv.data());
        } catch (const std::runtime_error &) {
            threw = true;
        }
        require(threw, "--read-folder without a directory is refused");
    }
}

srv::ServerConfig make_config(const std::vector<fs::path> & read_folders, const std::string & default_noise = "") {
    srv::ServerConfig config;
    config.backend = engine::core::BackendType::Cpu;
    config.ui_enabled = false;
    config.read_folders = read_folders;
    srv::ServerModelConfig model;
    model.id = "task";
    model.path = fs::temp_directory_path() / "audiocpp-read-folders-no-model";
    model.family = "loader_free_fixture";
    model.task = "tts";
    model.lazy = true;
    if (!default_noise.empty()) {
        model.default_request_options["noise_file"] = default_noise;
    }
    config.models.push_back(model);
    srv::ServerModelConfig live = model;
    live.id = "live";
    live.task = "asr";
    live.mode = "streaming";
    config.models.push_back(live);
    return config;
}

// The outcome of one POST: "HTTP <status>: <body>", or the exception a server
// fault leaves the handler with (here: the fixture model that does not exist).
template <typename State>
std::string post(State & state, const std::string & path, const std::string & body) {
    srv::HttpRequest request;
    request.method = "POST";
    request.path = path;
    request.body = body;
    request.headers["content-type"] = "application/json";
    try {
        const auto response = state.handle(request);
        return "HTTP " + std::to_string(response.status) + ": " + response.body;
    } catch (const std::exception & error) {
        return error.what();
    }
}

void require_reaches_model(const std::string & outcome, const std::string & what) {
    require(outcome.find("model path does not exist") != std::string::npos,
            what + ": did not get as far as the model load: " + outcome);
}

void require_http_refused(const std::string & outcome, const std::string & field, const std::string & what) {
    require(outcome.rfind("HTTP 400: ", 0) == 0 && outcome.find(field) != std::string::npos &&
                outcome.find("invalid_request_error") != std::string::npos,
            what + ": expected a 400 naming " + field + ", got " + outcome);
    require(outcome.find("audiocpp-read-folders") == std::string::npos && outcome.find(".bin") == std::string::npos,
            what + ": the refusal echoes the path: " + outcome);
}

std::string url_encoded(const std::string & text) {
    static const char * hex = "0123456789ABCDEF";
    std::string out;
    for (const unsigned char c : text) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out += '%';
            out.push_back(hex[c >> 4]);
            out.push_back(hex[c & 15]);
        }
    }
    return out;
}

// Live transcription with model options in the query: answered before the stream
// starts, so the body stream is never read.
template <typename State>
std::string post_live(State & state, const std::string & options_json) {
    std::istream pcm(nullptr);
    srv::HttpRequest request;
    request.method = "POST";
    request.path = "/v1/audio/transcriptions/live/details";
    request.query = "model=live&options=" + url_encoded(options_json);
    request.body_stream = &pcm;
    try {
        const auto response = state.handle(request);
        return "HTTP " + std::to_string(response.status) + (response.stream_body ? " stream" : "") + ": " +
               response.body;
    } catch (const std::exception & error) {
        return error.what();
    }
}

// A Drama 3 take sent as an acoustic_tokens artifact, naming its audio by path.
std::string take_artifact_body(const fs::path & audio) {
    const std::string take = "{\"text\":\"hi\",\"audio_path\":" + json_string(slashed(audio)) + "}";
    const auto payload = minitts::app::base64_encode(reinterpret_cast<const uint8_t *>(take.data()), take.size());
    return "{\"model\":\"task\",\"text\":\"hi\",\"artifacts\":[{\"id\":\"t\",\"kind\":\"acoustic_tokens\","
           "\"payload\":" + json_string(payload) + "}]}";
}

// A voice name a model may join into model_root/embeddings/<name> must not be a path.
template <typename State>
void verify_voice_names(State & state, const std::string & label) {
    for (const std::string & name : {std::string("../../x"), std::string("C:/x"), std::string("a\\b"),
                                     std::string("x:y"), std::string("..")}) {
        const auto speech = post(state, "/v1/audio/speech",
                                 "{\"model\":\"task\",\"input\":\"hi\",\"voice\":" + json_string(name) + "}");
        require(speech.rfind("HTTP 400: ", 0) == 0 && speech.find("voice must be a voice name") != std::string::npos,
                label + " speech voice " + name + ": " + speech);
        const auto task = post(state, "/v1/tasks/run",
                               "{\"model\":\"task\",\"text\":\"hi\",\"voice_id\":" + json_string(name) + "}");
        require(task.rfind("HTTP 400: ", 0) == 0 && task.find("voice_id must be a voice name") != std::string::npos,
                label + " task voice_id " + name + ": " + task);
    }
    require_reaches_model(post(state, "/v1/audio/speech", "{\"model\":\"task\",\"input\":\"hi\",\"voice\":\"alba\"}"),
                          label + " plain voice name");
    require_reaches_model(post(state, "/v1/tasks/run", "{\"model\":\"task\",\"text\":\"hi\",\"voice_id\":\"alba-2\"}"),
                          label + " plain voice_id");
}

std::string artifact_body(const std::string & path) {
    return "{\"model\":\"task\",\"text\":\"hi\",\"artifacts\":[{\"id\":\"x\",\"kind\":\"custom\",\"path\":" +
           json_string(path) + "}]}";
}

template <typename State>
void verify_server(const Tree & tree, const std::string & label) {
    {
        // No read folders: upstream behaviour, any file is read.
        State state(make_config({}), fs::current_path());
        verify_voice_names(state, label + " no folders");
        require_reaches_model(post(state, "/v1/tasks/run", artifact_body(slashed(tree.outside))),
                              label + " no folders: artifact outside");
        require_reaches_model(
            post(state, "/v1/tasks/run",
                 "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"noise_file\":" + json_string(slashed(tree.outside)) + "}}"),
            label + " no folders: option outside");
    }

    State state(make_config({tree.dpc, tree.other}), fs::current_path());
    require_reaches_model(post(state, "/v1/tasks/run", artifact_body(slashed(tree.inside))), label + " artifact inside");
    require_reaches_model(post(state, "/v1/tasks/run", artifact_body(slashed(tree.other_file))),
                          label + " artifact in the second folder");
    const std::vector<std::pair<std::string, std::string>> outside_paths = {
        {"outside", slashed(tree.outside)},
        {".. escape", slashed(tree.dpc) + "/../outside.bin"},
        {"common prefix", slashed(tree.secret)},
        {"UNC", "//server/share/in.bin"},
        {"device", "\\\\?\\" + tree.inside.string()},
    };
    for (const auto & [what, path] : outside_paths) {
        require_http_refused(post(state, "/v1/tasks/run", artifact_body(path)), "artifacts[0].path",
                             label + " artifact " + what);
        require_http_refused(
            post(state, "/v1/tasks/batch",
                 "{\"model\":\"task\",\"requests\":[{\"text\":\"hi\"},{\"text\":\"hi\",\"artifacts\":[{\"id\":\"x\","
                 "\"kind\":\"custom\",\"path\":" + json_string(path) + "}]}]}"),
            "artifacts[0].path", label + " batch artifact " + what);
        require_http_refused(
            post(state, "/v1/tasks/run", "{\"model\":\"task\",\"text\":\"hi\",\"voice_ref\":" + json_string(path) + "}"),
            "voice_ref", label + " task voice_ref " + what);
        require_http_refused(
            post(state, "/v1/audio/speech",
                 "{\"model\":\"task\",\"input\":\"hi\",\"voice_ref\":{\"type\":\"path\",\"path\":" + json_string(path) + "}}"),
            "voice_ref.path", label + " speech voice_ref " + what);
        require_http_refused(
            post(state, "/v1/audio/transcriptions", "{\"model\":\"task\",\"audio_path\":" + json_string(path) + "}"),
            "audio_path", label + " transcription audio_path " + what);
        require_http_refused(
            post(state, "/v1/tasks/run", "{\"model\":\"task\",\"text\":\"hi\",\"source_audio\":" + json_string(path) + "}"),
            "source_audio", label + " task source_audio " + what);
        const std::string option_body =
            "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"semantic_prefix_file\":" + json_string(path) + "}}";
        require_http_refused(post(state, "/v1/tasks/run", option_body), "options.semantic_prefix_file",
                             label + " option " + what);
        require_http_refused(post(state, "/v1/tasks/stream",
                                  "{\"model\":\"task\",\"stream_format\":\"sse\",\"request\":" + option_body + "}"),
                             "options.semantic_prefix_file", label + " streamed option " + what);
    }
    require_reaches_model(
        post(state, "/v1/tasks/run",
             "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"noise_file\":" + json_string(slashed(tree.inside)) + "}}"),
        label + " option inside");
    require_http_refused(
        post(state, "/v1/tasks/run",
             "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"semantic_prefix_audio\":" +
                 json_string(slashed(tree.outside)) + "}}"),
        "options.semantic_prefix_audio", label + " semantic_prefix_audio outside");
    require_reaches_model(
        post(state, "/v1/tasks/run",
             "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"semantic_prefix_audio\":" +
                 json_string(slashed(tree.inside)) + "}}"),
        label + " semantic_prefix_audio inside");
    require_http_refused(
        post(state, "/v1/tasks/run",
             "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"multi_reference_cond\":" +
                 json_string("[{\"audio\":" + json_string(slashed(tree.outside)) + ",\"text\":\"hi\"}]") + "}}"),
        "options.multi_reference_cond", label + " multi_reference_cond naming a file outside");
    require_http_refused(post(state, "/v1/tasks/run", take_artifact_body(tree.outside)), "artifacts[0].payload",
                         label + " take artifact naming a file outside");
    require_reaches_model(post(state, "/v1/tasks/run", take_artifact_body(tree.inside)),
                          label + " take artifact naming a file inside");
    {
        const auto takes_outside = tree.dpc / "http_takes_outside.json";
        const auto takes_inside = tree.dpc / "http_takes_inside.json";
        write_file(takes_outside, "[{\"text\":\"hi\",\"audio_path\":" + json_string(slashed(tree.outside)) + "}]");
        write_file(takes_inside, "[{\"text\":\"hi\",\"audio_path\":" + json_string(slashed(tree.inside)) + "}]");
        require_http_refused(
            post(state, "/v1/tasks/run",
                 "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"previous_takes_file\":" +
                     json_string(slashed(takes_outside)) + "}}"),
            "options.previous_takes_file", label + " previous_takes_file naming outside");
        require_reaches_model(
            post(state, "/v1/tasks/run",
                 "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"previous_takes_file\":" +
                     json_string(slashed(takes_inside)) + "}}"),
            label + " previous_takes_file naming inside");
    }
    require_reaches_model(
        post(state, "/v1/tasks/run",
             "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"max_active_paths\":\"4\"}}"),
        label + " max_active_paths is a number");
    verify_voice_names(state, label);
    require_http_refused(post_live(state, "{\"noise_file\":" + json_string(slashed(tree.outside)) + "}"),
                         "options.noise_file", label + " live option outside");
    {
        const auto live = post_live(state, "{\"noise_file\":" + json_string(slashed(tree.inside)) + "}");
        require(live.rfind("HTTP 200 stream", 0) == 0, label + " live option inside did not start the stream: " + live);
    }

    // A path the server configuration supplies is not a request path.
    State configured(make_config({tree.dpc}, slashed(tree.outside)), fs::current_path());
    require_reaches_model(post(configured, "/v1/tasks/run", "{\"model\":\"task\",\"text\":\"hi\"}"),
                          label + " configured default option outside");
    require_http_refused(
        post(configured, "/v1/tasks/run",
             "{\"model\":\"task\",\"text\":\"hi\",\"options\":{\"noise_file\":" + json_string(slashed(tree.secret)) + "}}"),
        "options.noise_file", label + " request overriding a configured option");
    std::cout << label << " server read folders passed\n";
}

}  // namespace

int main() {
    try {
        const Tree tree;
        test_folders(tree);
        test_options(tree);
        test_config(tree);
        verify_server<srv::ServerState>(tree, "serial");
        verify_server<srv::ParallelServerState>(tree, "parallel");
        std::cout << "server read folders tests passed\n";
        return 0;
    } catch (const std::exception & ex) {
        std::cerr << "server read folders test failed: " << ex.what() << "\n";
        return 1;
    }
}
