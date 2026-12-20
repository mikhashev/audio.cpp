#pragma once

#include <optional>
#include <string>

namespace engine::models::ace_music {

// Key, metre and tempo an ABC score gives the plan, written the way the plan
// writes them. A header the plan has no spelling for leaves its value empty.
struct ScoreMetas {
    std::string bpm, keyscale, timesignature;
};

// The score through its last bar line, empty when it has no K: header or no
// complete bar. The text should end with a line break.
std::string score_complete_prefix(const std::string & text);

ScoreMetas score_metas(const std::string & score);

// Plan values the model has to write; empty means the model's own.
struct PlanGiven {
    std::string bpm, duration, keyscale, timesignature;
};

// A closed plan checked against the given values, in the order the model
// writes its fields. The first field that is missing or written differently
// gives the plan cut at that field, with the field written as given, for the
// model to continue from. Empty when every given field reads as given.
std::optional<std::string> plan_force(const std::string & plan, const PlanGiven & given);

// str.strip() on ASCII whitespace.
std::string strip_text(const std::string & text);

} // namespace engine::models::ace_music
