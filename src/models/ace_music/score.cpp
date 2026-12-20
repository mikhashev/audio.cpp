// ABC score handling and plan-field forcing for ACE Music covers.
// Ported from acemusic.cpp src/prompt.h (lm_score_complete_prefix,
// lm_score_header, lm_score_metas, lm_plan_lines, lm_plan_force) and
// src/stages.h. Copyright (c) 2023-2026 The acemusic.cpp authors. MIT License.
// See THIRD_PARTY_NOTICES.md in this directory.
#include "engine/models/ace_music/score.h"

#include "engine/framework/runtime/errors.h"

#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace engine::models::ace_music {
namespace {

bool is_space(unsigned char c) {
    return c == ' ' || (c >= '\t' && c <= '\r') || (c >= 0x1C && c <= 0x1F);
}

bool all_digits(const std::string & s) {
    return !s.empty() && s.find_first_not_of("0123456789") == std::string::npos;
}

// The value of the first header line of a score that starts with the two
// characters of tag, stripped.
bool score_header(const std::string & score, const char * tag, std::string * value) {
    for (size_t from = 0; from < score.size();) {
        size_t to = score.find('\n', from);
        to = to == std::string::npos ? score.size() : to;
        if (!score.compare(from, 2, tag)) {
            *value = strip_text(score.substr(from + 2, to - from - 2));
            return true;
        }
        from = to + 1;
    }
    return false;
}

struct PlanLine {
    size_t start;
    std::string key, value;
};

std::vector<PlanLine> plan_lines(const std::string & plan) {
    std::vector<PlanLine> lines;
    for (size_t from = 0; from < plan.size();) {
        size_t to = plan.find('\n', from);
        to = to == std::string::npos ? plan.size() : to;
        size_t end = from;
        while (end < to && ((plan[end] >= 'a' && plan[end] <= 'z') || plan[end] == '_'))
            ++end;
        if (end > from && end < to && plan[end] == ':')
            lines.push_back({from, plan.substr(from, end - from), strip_text(plan.substr(end + 1, to - end - 1))});
        from = to + 1;
    }
    return lines;
}

// The fields in the order the model was trained to write them.
constexpr std::array<const char *, 6> kPlanFields{"bpm", "caption", "duration", "keyscale", "language", "timesignature"};

int plan_field_index(const std::string & key) {
    for (size_t i = 0; i < kPlanFields.size(); ++i)
        if (key == kPlanFields[i])
            return static_cast<int>(i);
    return -1;
}

} // namespace

std::string strip_text(const std::string & text) {
    size_t begin = 0, end = text.size();
    while (begin < end && is_space(static_cast<unsigned char>(text[begin])))
        ++begin;
    while (end > begin && is_space(static_cast<unsigned char>(text[end - 1])))
        --end;
    return text.substr(begin, end - begin);
}

std::string score_complete_prefix(const std::string & text) {
    // The key field closes the header.
    size_t header = std::string::npos;
    for (size_t from = 0; from < text.size();) {
        const size_t to = text.find('\n', from);
        if (to == std::string::npos)
            break;
        if (!text.compare(from, 2, "K:")) {
            header = to + 1;
            break;
        }
        from = to + 1;
    }
    if (header == std::string::npos)
        return "";
    // Comments, field lines and quoted chord names can hold bar characters.
    std::string notation = text.substr(header);
    const auto blank = [&](size_t from, size_t to) {
        for (size_t i = from; i < to; ++i)
            notation[i] = ' ';
    };
    for (size_t i = 0; i < notation.size();) {
        if (i == 0 || notation[i - 1] == '\n') {
            size_t j = i;
            while (j < notation.size() && is_space(static_cast<unsigned char>(notation[j])))
                ++j;
            const bool field = j + 1 < notation.size() && std::isalpha(static_cast<unsigned char>(notation[j])) &&
                               notation[j + 1] == ':';
            if (j < notation.size() && (notation[j] == '%' || field)) {
                size_t end = notation.find('\n', j);
                end = end == std::string::npos ? notation.size() : end;
                blank(i, end);
                i = end;
                continue;
            }
        }
        size_t end = std::string::npos;
        if (notation[i] == '"') {
            end = notation.find_first_of("\"\n", i + 1);
            end = end != std::string::npos && notation[end] == '"' ? end + 1 : std::string::npos;
        } else if (notation[i] == '%') {
            end = notation.find('\n', i);
            end = end == std::string::npos ? notation.size() : end;
        }
        if (end == std::string::npos) {
            ++i;
        } else {
            blank(i, end);
            i = end > i ? end : i + 1;
        }
    }
    size_t boundary = 0;
    for (size_t i = 0; i < notation.size();) {
        if (notation[i] == '|') {
            i += i + 1 < notation.size() && std::strchr("|]:", notation[i + 1]) ? 2 : 1;
            boundary = i;
        } else if (notation[i] == ':' && i + 1 < notation.size() && notation[i + 1] == '|') {
            i += 2;
            boundary = i;
        } else {
            ++i;
        }
    }
    if (notation.substr(0, boundary).find_first_of("ABCDEFGabcdefgzZ") == std::string::npos)
        return "";
    return text.substr(0, header + boundary);
}

ScoreMetas score_metas(const std::string & score) {
    ScoreMetas metas;
    std::string value;
    if (score_header(score, "K:", &value) && !value.empty() && value[0] >= 'A' && value[0] <= 'G') {
        const size_t at = value.size() > 1 && (value[1] == '#' || value[1] == 'b') ? 2 : 1;
        const auto mode = value.substr(at);
        const bool minor = mode == "m" || mode == "min" || mode == "minor";
        if (minor || mode.empty() || mode == "maj" || mode == "major")
            metas.keyscale = value.substr(0, 1) + (at == 2 ? (value[1] == 'b' ? "\xE2\x99\xAD" : "#") : "") +
                             (minor ? " minor" : " major");
    }
    // A number of the metre or the tempo has a few digits: a longer one is no music and is refused, not parsed.
    const auto bounded = [](const std::string & digits, size_t most, const char * field) {
        if (digits.size() > most)
            throw runtime::InvalidRequestError(std::string("ACE Music score ") + field + " header holds a number of more than " +
                                               std::to_string(most) + " digits");
    };
    size_t slash = 0;
    if (score_header(score, "M:", &value) && (slash = value.find('/')) != std::string::npos &&
        all_digits(value.substr(0, slash)) && all_digits(value.substr(slash + 1))) {
        const auto num = value.substr(0, slash);
        const auto den = value.substr(slash + 1);
        bounded(num, 3, "M:");
        bounded(den, 3, "M:");
        if (std::atoi(num.c_str()) < 1 || std::atoi(den.c_str()) < 1)
            throw runtime::InvalidRequestError("ACE Music score M: header needs a metre of positive numbers, not " + value);
        metas.timesignature = num;
    }
    size_t equal = 0;
    if (score_header(score, "Q:", &value) && (slash = value.find('/')) != std::string::npos &&
        (equal = value.find('=')) != std::string::npos && equal > slash) {
        const auto num = value.substr(0, slash);
        const auto den = strip_text(value.substr(slash + 1, equal - slash - 1));
        const auto tempo = strip_text(value.substr(equal + 1));
        const size_t dot = tempo.find('.');
        const bool whole = all_digits(tempo) ||
                           (dot != std::string::npos && all_digits(tempo.substr(0, dot)) && all_digits(tempo.substr(dot + 1)));
        if (all_digits(num) && all_digits(den) && whole) {
            bounded(num, 4, "Q:");
            bounded(den, 4, "Q:");
            bounded(tempo, 9, "Q:");
            const double numerator = std::atof(num.c_str()), denominator = std::atof(den.c_str());
            if (numerator <= 0 || denominator <= 0)
                throw runtime::InvalidRequestError("ACE Music score Q: header needs a note length of positive numbers, not " +
                                                   num + "/" + den);
            const double quarter = std::atof(tempo.c_str()) * 4 * numerator / denominator;
            if (!std::isfinite(quarter) || quarter <= 0 || quarter > 10000)
                throw runtime::InvalidRequestError("ACE Music score Q: header gives a tempo of " + std::to_string(quarter) +
                                                   " quarter notes a minute, outside (0, 10000]");
            char buffer[64];
            std::snprintf(buffer, sizeof(buffer), quarter == std::floor(quarter) ? "%.0f" : "%.1f", quarter);
            metas.bpm = buffer;
        }
    }
    return metas;
}

std::optional<std::string> plan_force(const std::string & plan, const PlanGiven & given) {
    const auto lines = plan_lines(plan);
    const std::array<const std::string *, 6> values{&given.bpm, nullptr, &given.duration,
                                                   &given.keyscale, nullptr, &given.timesignature};
    for (size_t i = 0; i < kPlanFields.size(); ++i) {
        if (!values[i] || values[i]->empty())
            continue;
        const std::string key = kPlanFields[i];
        const PlanLine * written = nullptr;
        for (const auto & line : lines) {
            if (line.key == key) {
                written = &line;
                break;
            }
        }
        if (written && written->value == *values[i])
            continue;
        // A missing field goes before the first field that follows it in the plan.
        size_t cut = written ? written->start : plan.find("</think>");
        for (const auto & line : lines)
            if (!written && plan_field_index(line.key) > plan_field_index(key) && line.start < cut)
                cut = line.start;
        return plan.substr(0, cut) + key + ": " + *values[i] + "\n";
    }
    return std::nullopt;
}

} // namespace engine::models::ace_music
