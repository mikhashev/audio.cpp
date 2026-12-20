// ABC score handling and plan forcing of ACE Music covers. Each rule is
// pinned on the form of the report and on its neighbour: another separator,
// another order, an empty value.
#include "engine/models/ace_music/score.h"

#include <iostream>
#include <string>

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
} // namespace

int main() {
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
