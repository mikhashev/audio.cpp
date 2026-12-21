// ABC score handling and plan forcing of ACE Music covers. Each rule is
// pinned on the form of the report and on its neighbour: another separator,
// another order, an empty value.
#include "engine/framework/runtime/errors.h"
#include "engine/framework/runtime/local_files.h"
#include "engine/models/ace_music/request_input.h"
#include "engine/models/ace_music/score.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

using namespace engine::models::ace_music;

namespace {
int failures = 0;

void expect(bool ok, const std::string & what) {
    if (!ok) {
        std::cerr << "FAILED: " << what << "\n";
        ++failures;
    }
}

void expect_eq(const std::string & got, const std::string & want, const std::string & what) {
    if (got != want) {
        std::cerr << "FAILED: " << what << "\n  got  [" << got << "]\n  want [" << want << "]\n";
        ++failures;
    }
}

// True when f throws an InvalidRequestError whose message holds `part`.
template <typename F>
bool refused(F && f, const std::string & part) {
    try {
        f();
    } catch (const engine::runtime::InvalidRequestError & error) {
        return std::string(error.what()).find(part) != std::string::npos;
    } catch (...) {
    }
    return false;
}

void write_file(const std::filesystem::path & path, const std::string & content) {
    std::ofstream(path, std::ios::binary) << content;
}

void request_input_tests() {
    // Music codes: a list, an array, and the neighbours that are not codes.
    expect(parse_music_codes("1,2, 3", "t") == std::vector<int32_t>({1, 2, 3}), "codes after commas and spaces");
    expect(parse_music_codes("[1,2]\n[3]", "t") == std::vector<int32_t>({1, 2, 3}), "codes in an array with a line break");
    expect(parse_music_codes("007,32767", "t") == std::vector<int32_t>({7, 32767}), "leading zeros and the last code");
    expect(refused([] { parse_music_codes("123+456", "t"); }, "plain decimal"), "123+456 is not two codes");
    expect(refused([] { parse_music_codes("+5", "t"); }, "plain decimal"), "a sign is refused");
    expect(refused([] { parse_music_codes("-5", "t"); }, "plain decimal"), "a negative code is refused");
    expect(refused([] { parse_music_codes("1.5", "t"); }, "plain decimal"), "a fraction is refused");
    expect(refused([] { parse_music_codes("12abc", "t"); }, "plain decimal"), "a letter after a code is refused");
    expect(refused([] { parse_music_codes("32768", "t"); }, "[0, 32768)"), "a code past the range");
    expect(refused([] { parse_music_codes("99999999999999999999", "t"); }, "[0, 32768)"), "a code past any integer");
    expect(refused([] { parse_music_codes(std::string("1,2\0,3", 6), "t"); }, "plain decimal"), "a NUL byte hides the rest");
    expect(refused([] { parse_music_codes("", "t"); }, "no music code"), "no code");
    expect(refused([] { parse_music_codes(" , ,", "t"); }, "no music code"), "separators only");
    {
        std::string many;
        for (int i = 0; i < 24577; ++i)
            many += "1,";
        expect(refused([&] { parse_music_codes(many, "t"); }, "more than 24576"), "more codes than the context holds");
        many.resize(24576 * 2);
        expect(parse_music_codes(many, "t").size() == 24576, "exactly the context's codes");
    }

    // The section of a source.
    const auto at = [](std::optional<float> from, std::optional<float> to, int64_t available) {
        return source_section(from, to, available);
    };
    expect(at({}, {}, 100).first == 0 && at({}, {}, 100).last == 100, "no bounds is the whole source");
    expect(at(1.0F, 3.0F, 100).first == 24 && at(1.0F, 3.0F, 100).last == 74, "seconds to even frames");
    expect(at(0.0F, -1.0F, 101).last == 100, "-1 is the end, rounded to a pair");
    expect(at({}, 1e20F, 100).last == 100, "a huge end is the end of the source");
    expect(refused([] { source_section(1e20F, {}, 100); }, "empty section"), "a huge start leaves nothing");
    expect(refused([] { source_section(1e20F, 1e30F, 100); }, "empty section"), "a huge start and end leave nothing");
    expect(refused([] { source_section(-1.0F, {}, 100); }, "source_start"), "a negative start");
    expect(refused([] { source_section(-0.5F, {}, 100); }, "source_start"), "a small negative start");
    expect(refused([] { source_section({}, -2.0F, 100); }, "source_end"), "a negative end other than -1");
    expect(refused([] { source_section(2.0F, 1.0F, 100); }, "empty section"), "an end before the start");
    expect(refused([] { source_section(std::numeric_limits<float>::quiet_NaN(), {}, 100); }, "source_start"), "a NaN start");
    expect(refused([] { source_section({}, std::numeric_limits<float>::quiet_NaN(), 100); }, "source_end"), "a NaN end");
    expect(refused([] { source_section(1.0F, std::numeric_limits<float>::quiet_NaN(), 100); }, "source_end"), "a NaN end after a start");
    expect(refused([] { source_section({}, -0.5F, 100); }, "source_end"), "a small negative end");
    expect(refused([] { source_section({}, -std::numeric_limits<float>::infinity(), 100); }, "source_end"), "a negative infinite end");
    expect(at({}, std::numeric_limits<float>::infinity(), 100).last == 100, "an infinite end is the end of the source");
    expect(at(1.0F, -1.0F, 100).first == 24 && at(1.0F, -1.0F, 100).last == 100, "-1 after a start is the end of the source");
    expect(at({}, 0.5F, 100).last == 12, "a small positive end is still a section");

    // Latents: the shape and every value finite.
    const auto latents_bytes = [](size_t floats, float first) {
        std::vector<float> values(floats, 0.5F);
        if (!values.empty())
            values[0] = first;
        std::vector<std::byte> bytes(values.size() * sizeof(float));
        std::memcpy(bytes.data(), values.data(), bytes.size());
        return bytes;
    };
    expect(latents_from_bytes(latents_bytes(256, 1.0F), "t").size() == 256, "two frames of latents");
    expect(refused([&] { latents_from_bytes(latents_bytes(100, 1.0F), "t"); }, "128 per frame"), "a partial frame");
    expect(refused([&] { latents_from_bytes({}, "t"); }, "128 per frame"), "no latents");
    expect(refused([&] { latents_from_bytes(latents_bytes(256, std::nanf("")), "t"); }, "finite"), "a NaN latent");
    expect(refused([&] { latents_from_bytes(latents_bytes(256, std::numeric_limits<float>::infinity()), "t"); }, "finite"),
           "an infinite latent");
    expect(refused([&] { latents_from_bytes(latents_bytes(256, -std::numeric_limits<float>::infinity()), "t"); }, "finite"),
           "a negative infinite latent");
    {
        auto last = latents_bytes(256, 1.0F);
        const float inf = std::numeric_limits<float>::infinity();
        std::memcpy(last.data() + last.size() - sizeof(float), &inf, sizeof(float));
        expect(refused([&] { latents_from_bytes(last, "t"); }, "finite"), "an infinite latent in the last value");
    }
    expect(refused([&] { latents_from_bytes(latents_bytes(128 * 24577, 1.0F), "t"); }, "24576 frames"), "more frames than the context");

    // Files a request names: bounded, local, and never in a server.
    const auto dir = std::filesystem::temp_directory_path() / "ace_music_request_input_test";
    std::filesystem::create_directories(dir);
    const auto file = dir / "score.abc";
    write_file(file, "X:1\nK:C\nC D E F |\n");
    const auto name = file.string();
    expect(read_request_text_file("score_file", name, 1024) == "X:1\nK:C\nC D E F |\n", "a small file is read");
    expect(refused([&] { read_request_text_file("score_file", name, 4); }, "at most 4 bytes"), "a file over the limit");
    expect(read_request_text_file("score_file", name, 18).size() == 18, "a file at the limit");
    expect(refused([&] { read_request_text_file("score_file", (dir / "none").string(), 1024); }, "readable regular file"), "a missing file");
    expect(refused([&] { read_request_text_file("score_file", dir.string(), 1024); }, "readable regular file"), "a directory");
    expect(refused([&] { read_request_text_file("score_file", "\\\\host\\share\\a.abc", 1024); }, "network or device"), "a UNC path");
    expect(refused([&] { read_request_text_file("score_file", "//host/share/a.abc", 1024); }, "network or device"), "a UNC path with slashes");
    expect(refused([&] { read_request_text_file("score_file", "\\\\?\\C:\\a.abc", 1024); }, "network or device"), "a device path");
    expect(refused([&] { read_request_text_file("score_file", name + std::string(1, '\0') + "x", 1024); }, "not a file path"), "a NUL in a path");
    {
        // No file error repeats the path or tells a missing file from a large one.
        const auto message = [&](const std::string & path, uint64_t limit) {
            try {
                read_request_file("score_file", path, limit);
            } catch (const std::exception & error) {
                return std::string(error.what());
            }
            return std::string();
        };
        const auto missing = message((dir / "secret_name_none.abc").string(), 4);
        const auto large = message(name, 4);
        expect(!missing.empty() && missing == large, "a missing file and a large one read the same");
        expect(missing.find("secret_name_none") == std::string::npos && missing.find(dir.string()) == std::string::npos,
               "a file error does not repeat the path");
        expect(message("//host/share/secret_unc.abc", 1024).find("secret_unc") == std::string::npos, "a UNC error does not repeat the path");
    }
    engine::runtime::set_request_local_files_allowed(false);
    expect(refused([&] { read_request_text_file("score_file", name, 1024); }, "not read by a server"), "a server reads no request file");
    expect(refused([&] { read_request_file("source_latents_file", name, 1024); }, "not read by a server"), "a server reads no latents file");
    engine::runtime::set_request_local_files_allowed(true);
    expect(read_request_file("source_latents_file", name, 1024).size() == 18, "a client may read files again");

    // An inline value and the file of the same option: one of them, never both, on a client and on a server.
    {
        using Options = std::unordered_map<std::string, std::string>;
        const std::string inline_score = "X:1\nK:G\nG A B c |";
        expect(text_option_or_file(Options{{"score", inline_score}}, "score", "score_file", 1024) == inline_score,
               "the inline score alone");
        expect(text_option_or_file(Options{{"score_file", name}}, "score", "score_file", 1024) == "X:1\nK:C\nC D E F |\n",
               "the score file alone on a client");
        expect(text_option_or_file(Options{}, "score", "score_file", 1024).empty(), "no score at all");
        expect(text_option_or_file(Options{{"score", ""}, {"score_file", name}}, "score", "score_file", 1024).size() == 18,
               "an empty inline score is no score, so the file is read");
        expect(text_option_or_file(Options{{"score", inline_score}, {"score_file", ""}}, "score", "score_file", 1024) == inline_score,
               "an empty score file is no file");
        expect(refused([&] { text_option_or_file(Options{{"score", inline_score}, {"score_file", name}}, "score", "score_file", 1024); },
                       "not both"),
               "a score and a score file are refused");
        expect(refused([&] {
                   text_option_or_file(Options{{"source_tokens", "1,2"}, {"source_tokens_file", name}}, "source_tokens",
                                       "source_tokens_file", 1024);
               }, "source_tokens or source_tokens_file, not both"),
               "codes and a codes file are refused");
        expect(refused([&] { text_option_or_file(Options{{"score", "X"}, {"score_file", (dir / "none").string()}}, "score", "score_file", 1024); },
                       "not both"),
               "both are refused before the file is looked at");
        expect(refused([&] { text_option_or_file(Options{{"score", inline_score}}, "score", "score_file", 4); }, "larger than 4 bytes"),
               "an inline score over the limit");

        std::vector<std::byte> payload(256 * sizeof(float));
        expect(source_latents_input(Options{}, &payload).size() == 256, "the latents artifact alone");
        expect(source_latents_input(Options{{"source_latents_file", ""}}, &payload).size() == 256, "an empty latents file is no file");
        expect(refused([&] { source_latents_input(Options{{"source_latents_file", name}}, &payload); }, "not both"),
               "a latents artifact and a latents file are refused");
        expect(refused([&] { source_latents_input(Options{}, nullptr); }, "needs the latents"), "no latents at all");
        expect(refused([&] { source_latents_input(Options{{"source_latents_file", name}}, nullptr); }, "128 per frame"),
               "the latents file alone is read on a client");

        engine::runtime::set_request_local_files_allowed(false);
        expect(refused([&] { text_option_or_file(Options{{"score", inline_score}, {"score_file", name}}, "score", "score_file", 1024); },
                       "not both"),
               "a server refuses a score and a score file as well");
        expect(refused([&] { text_option_or_file(Options{{"score_file", name}}, "score", "score_file", 1024); }, "not read by a server"),
               "a server refuses the score file alone");
        expect(text_option_or_file(Options{{"score", inline_score}}, "score", "score_file", 1024) == inline_score,
               "a server takes the inline score");
        expect(refused([&] { source_latents_input(Options{{"source_latents_file", name}}, &payload); }, "not both"),
               "a server refuses a latents artifact with a latents file");
        expect(source_latents_input(Options{}, &payload).size() == 256, "a server takes the latents artifact");
        engine::runtime::set_request_local_files_allowed(true);
    }
    std::error_code ignored;
    std::filesystem::remove_all(dir, ignored);

    // A continuation window that starts inside the committed part keeps the commit where it was.
    // Grow policy, 768-frame windows, a cut in [514, 766]: the first window is 768 frames from cut - 256.
    for (const int64_t cut : {514, 600, 766}) {
        const int64_t start = cut - 256, end = 768;
        const auto stable = window_stable_end(cut, start, end, 256, false);
        expect(stable >= cut, "the stable end of a window does not fall behind the cut " + std::to_string(cut));
        // The count of samples the window publishes is what the decode callback compares offsets with.
        expect(stable * 1920 - cut * 1920 >= 0, "its stable samples do not wrap at the cut " + std::to_string(cut));
    }
    expect(window_stable_end(0, 0, 768, 256, false) == 512, "a first window keeps 256 frames back");
    expect(window_stable_end(512, 256, 1024, 256, false) == 768, "a later window as before");
    expect(window_stable_end(0, 0, 100, 256, false) == 50, "a short window keeps half");
    expect(window_stable_end(0, 0, 100, 256, true) == 100, "the final window is final to its end");
    expect(window_stable_end(700, 600, 700, 256, true) == 700, "the final window at the commit");
    expect(window_stable_end(768, 512, 768, 256, false) == 768, "a window that adds nothing past the commit");

    // The crossfade ends inside the window, however short the window is.
    expect(crossfade_frames(256 * 1920, 768 * 1920) == 256 * 1920, "a long window fades all of the pending audio");
    expect(crossfade_frames(256 * 1920, 100 * 1920) == 100 * 1920, "a short window ends the fade at its end");
    expect(crossfade_frames(0, 100) == 0, "nothing pending, nothing to fade");
    expect(crossfade_frames(100, -5) == 0, "a window behind the commit fades nothing");
}

} // namespace

int main() {
    request_input_tests();

    // Complete bars only, from the K: header on.
    const std::string head = "X:1\nM:4/4\nK:C\n";
    expect_eq(score_complete_prefix(head + "|: C2 E2 G2 E2 | D2 F2 A2 F2 | E2 G\n"), head + "|: C2 E2 G2 E2 | D2 F2 A2 F2 |",
              "a partial last bar is dropped");
    expect_eq(score_complete_prefix(head + "C2 E2 G2 E2 | D2 F2 A2 F2 :|\n"), head + "C2 E2 G2 E2 | D2 F2 A2 F2 :|",
              "a repeat bar line closes a bar");
    expect_eq(score_complete_prefix(head + "C2 E2 G2 E2 |]\n"), head + "C2 E2 G2 E2 |]", "a final bar line closes a bar");
    expect_eq(score_complete_prefix(head + "C2 E2 G2 E2 || D2\n"), head + "C2 E2 G2 E2 ||", "a double bar line closes a bar");
    expect_eq(score_complete_prefix("X:1\r\nK:C\r\nC2 E2 |\r\n"), "X:1\r\nK:C\r\nC2 E2 |", "carriage returns do not hide a bar line");
    expect(score_complete_prefix("X:1\nM:4/4\nC2 E2 | G2 |\n").empty(), "a score without a K: header gives nothing");
    expect(score_complete_prefix(head + "C2 E2 G2 E2\n").empty(), "a score without a bar line gives nothing");
    expect(score_complete_prefix(head + "| |\n").empty(), "bar lines around no note give nothing");
    expect(score_complete_prefix("").empty(), "an empty text gives nothing");
    expect_eq(score_complete_prefix(head + "\"C|G\" C2 E2 |\n"), head + "\"C|G\" C2 E2 |", "a bar character in a chord name is not a bar line");
    expect_eq(score_complete_prefix(head + "C2 E2 | % a|b\nG2\n"), head + "C2 E2 |", "a bar character in a comment is not a bar line");
    expect_eq(score_complete_prefix(head + "C2 E2 |\nw: la|la\nG2\n"), head + "C2 E2 |", "a bar character in a field line is not a bar line");

    // Key, metre and tempo as the plan writes them.
    auto metas = [](const std::string & score) { return score_metas(score); };
    expect_eq(metas("K:C\n").keyscale, "C major", "C major");
    expect_eq(metas("K:Am\n").keyscale, "A minor", "A minor by m");
    expect_eq(metas("K:A minor\n").keyscale, "", "a spelled mode with a space has no plan spelling");
    expect_eq(metas("K:F#min\n").keyscale, "F# minor", "F# minor by min");
    expect_eq(metas("K:Bb\n").keyscale, "B\xE2\x99\xAD major", "B flat major");
    expect_eq(metas("K:Dmix\n").keyscale, "", "a church mode has no plan spelling");
    expect_eq(metas("K:  G  \n").keyscale, "G major", "spaces around the key");
    expect_eq(metas("M:6/8\n").timesignature, "6", "6/8 gives its numerator");
    expect_eq(metas("M:C\n").timesignature, "", "common time has no plan spelling");
    expect_eq(metas("M:4/x\n").timesignature, "", "a metre that is not two numbers");
    expect_eq(metas("Q:1/4=100\n").bpm, "100", "quarter note tempo");
    expect_eq(metas("Q: 1/4 = 100\n").bpm, "100", "spaces in the tempo");
    expect_eq(metas("Q:1/8=120\n").bpm, "60", "eighth note tempo in quarter notes");
    expect_eq(metas("Q:3/8=60\n").bpm, "90", "dotted quarter tempo in quarter notes");
    expect_eq(metas("Q:1/4=100.5\n").bpm, "100.5", "a fractional tempo");
    expect_eq(metas("Q:120\n").bpm, "", "a tempo without a note value");
    expect_eq(metas("Q:\"Allegro\" 1/4=x\n").bpm, "", "a tempo that is not a number");
    expect_eq(metas("X:1\nT:none\n").keyscale, "", "no key header");

    // A tempo or a metre of zeros or of a size no music has is refused, where it used to divide by zero or overflow a buffer.
    expect(refused([&] { metas("Q:1/0=120\n"); }, "positive"), "a zero note length");
    expect(refused([&] { metas("Q:0/0=120\n"); }, "positive"), "a zero over zero note length");
    expect(refused([&] { metas("Q:0/4=120\n"); }, "positive"), "a zero numerator");
    expect(refused([&] { metas("Q:1/4=0\n"); }, "outside"), "a zero tempo");
    expect(refused([&] { metas("Q:1/4=0.0\n"); }, "outside"), "a fractional zero tempo");
    expect(refused([&] { metas("Q: 1/0 = 120\n"); }, "positive"), "a zero note length with spaces around the equal sign");
    expect_eq(metas("Q: 1 / 0 = 120\n").bpm, "", "spaces inside the note length are no tempo to divide by");
    expect(refused([&] { metas("Q:99999999999999999999999999999999/4=120\n"); }, "digits"), "a long numerator");
    expect(refused([&] { metas("Q:1/4=99999999999999999999999999999999\n"); }, "digits"), "a long tempo");
    expect(refused([&] { metas("Q:9999/1=99999999\n"); }, "outside"), "a tempo past any music");
    expect(metas("Q:1/4=100.25\n").bpm == "100.2" || metas("Q:1/4=100.25\n").bpm == "100.3", "two decimals still print");
    expect(refused([&] { metas("M:0/0\n"); }, "positive"), "a metre of zeros");
    expect(refused([&] { metas("M:4/0\n"); }, "positive"), "a zero beat unit");
    expect(refused([&] { metas("M:0/4\n"); }, "positive"), "a zero beat count");
    expect(refused([&] { metas("M:99999999999/4\n"); }, "digits"), "a long beat count");
    expect_eq(metas("M:12/8\n").timesignature, "12", "12/8 still gives its numerator");

    // Plan values the model has to write.
    const std::string plan =
        "<think>\nbpm: 90\ncaption: A song\n  over two lines\nduration: 30\nkeyscale: A minor\nlanguage: en\ntimesignature: 3\n</think>";
    PlanGiven given;
    expect(!plan_force(plan, given).has_value(), "nothing given, nothing forced");
    given.bpm = "90";
    given.duration = "30";
    given.keyscale = "A minor";
    given.timesignature = "3";
    expect(!plan_force(plan, given).has_value(), "every given field reads as given");
    given.keyscale = "C major";
    {
        const auto forced = plan_force(plan, given);
        expect(forced.has_value(), "a different key is forced");
        if (forced)
            expect_eq(*forced, "<think>\nbpm: 90\ncaption: A song\n  over two lines\nduration: 30\nkeyscale: C major\n",
                      "the plan is cut at the key and the key written as given");
    }
    given.keyscale = "";
    given.bpm = "100";
    {
        const auto forced = plan_force(plan, given);
        expect(forced.has_value(), "a different tempo is forced");
        if (forced)
            expect_eq(*forced, "<think>\nbpm: 100\n", "the plan restarts from the tempo");
    }
    given.bpm = "";
    given.timesignature = "4";
    given.duration = "12.5";
    {
        const auto forced = plan_force(plan, given);
        expect(forced.has_value(), "the first departing field in the order of the plan is forced");
        if (forced)
            expect_eq(*forced, "<think>\nbpm: 90\ncaption: A song\n  over two lines\nduration: 12.5\n",
                      "the duration comes before the metre");
    }
    {
        // A field the model left out goes before the first field that follows it.
        PlanGiven missing;
        missing.keyscale = "G major";
        const auto forced = plan_force("<think>\nbpm: 90\nduration: 30\nlanguage: en\n</think>", missing);
        expect(forced.has_value(), "a missing key is forced");
        if (forced)
            expect_eq(*forced, "<think>\nbpm: 90\nduration: 30\nkeyscale: G major\n", "the key goes before the language");
        const auto at_end = plan_force("<think>\nbpm: 90\n</think>", missing);
        expect(at_end.has_value(), "a missing key is forced into a short plan");
        if (at_end)
            expect_eq(*at_end, "<think>\nbpm: 90\nkeyscale: G major\n", "the key goes before the closing tag");
    }
    expect(!plan_force("<think>\nbpm: 90\n</think>", PlanGiven{"90", "", "", ""}).has_value(), "a one-field plan reads as given");

    if (failures)
        return 1;
    std::cout << "ace_music score test passed\n";
    return 0;
}
