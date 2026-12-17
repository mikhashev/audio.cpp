// language=auto: the language picked from the logits of the step after <|startoftranscript|>, on synthetic logits
// (no checkpoint). Only language tokens compete, and the probability is the softmax over them.

#include "engine/models/crisperwhisper/model.h"

#include "test_assert.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using engine::models::crisperwhisper::select_language;
using engine::test::require;
using engine::test::require_close;
using engine::test::require_eq;

namespace {

using Languages = std::vector<std::pair<std::string, int32_t>>;

// A vocabulary of 12 tokens: 0..5 text, 6 <|startoftranscript|>, 7..9 languages, 10..11 task tokens.
const Languages kLanguages = {{"en", 7}, {"ru", 8}, {"de", 9}};

std::vector<float> logits_with(std::vector<std::pair<int32_t, float>> values) {
    std::vector<float> logits(12, -5.0f);
    for (const auto & [id, value] : values) {
        logits[static_cast<size_t>(id)] = value;
    }
    return logits;
}

bool throws(const std::vector<float> & logits, const Languages & languages) {
    try {
        (void) select_language(logits, languages);
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

void picks_the_most_likely_language() {
    const auto guess = select_language(logits_with({{7, 1.0f}, {8, 3.0f}, {9, 0.5f}}), kLanguages);
    require_eq(guess.code, std::string("ru"), "most likely language");
    require_eq(guess.token, 8, "its token");
}

void only_language_tokens_compete() {
    // A text token and a task token outrank every language; the language tokens still decide.
    const auto guess = select_language(logits_with({{2, 9.0f}, {10, 8.0f}, {7, 0.2f}, {8, -1.0f}, {9, 0.1f}}),
        kLanguages);
    require_eq(guess.code, std::string("en"), "non-language tokens are ignored");
}

void probability_is_the_softmax_over_languages() {
    // ru = 2, en = de = 0: p(ru) = e^2 / (e^2 + 2), whatever the other tokens hold.
    for (const float other : {-5.0f, 20.0f}) {
        auto logits = logits_with({{7, 0.0f}, {8, 2.0f}, {9, 0.0f}});
        logits[3] = other;
        const auto guess = select_language(logits, kLanguages);
        const double expected = std::exp(2.0) / (std::exp(2.0) + 2.0);
        require_close(static_cast<float>(guess.probability), static_cast<float>(expected), 1e-5f,
            "probability with a text logit of " + std::to_string(other));
    }
}

void order_of_the_list_does_not_matter() {
    const Languages shuffled = {{"de", 9}, {"ru", 8}, {"en", 7}};
    const auto logits = logits_with({{7, 1.0f}, {8, 3.0f}, {9, 0.5f}});
    require_eq(select_language(logits, shuffled).code, std::string("ru"), "shuffled list");
    // A tie goes to the first listed candidate, so the result is reproducible.
    const auto tied = logits_with({{7, 2.0f}, {8, 2.0f}, {9, 2.0f}});
    require_eq(select_language(tied, kLanguages).code, std::string("en"), "tie: first listed");
    require_eq(select_language(tied, shuffled).code, std::string("de"), "tie, shuffled: first listed");
    require_close(static_cast<float>(select_language(tied, kLanguages).probability), 1.0f / 3.0f, 1e-6f,
        "tie probability");
}

void suppressed_languages_are_skipped() {
    // A language whose logit is -inf (suppressed) is never picked, and the rest share the probability.
    const float inf = std::numeric_limits<float>::infinity();
    const auto guess = select_language(logits_with({{7, -inf}, {8, -inf}, {9, -3.0f}}), kLanguages);
    require_eq(guess.code, std::string("de"), "only finite language");
    require_close(static_cast<float>(guess.probability), 1.0f, 1e-6f, "single finite language");
}

void single_language() {
    const auto guess = select_language(logits_with({{8, -7.0f}}), {{"ru", 8}});
    require_eq(guess.code, std::string("ru"), "single candidate");
    require_close(static_cast<float>(guess.probability), 1.0f, 1e-6f, "single candidate probability");
}

void invalid_input_is_refused() {
    const float inf = std::numeric_limits<float>::infinity();
    require(throws(logits_with({}), {}), "no language tokens");
    require(throws(logits_with({}), {{"xx", 12}}), "token id past the vocabulary");
    require(throws(logits_with({}), {{"xx", -1}}), "negative token id");
    require(throws(logits_with({{7, -inf}, {8, -inf}, {9, -inf}}), kLanguages), "every language suppressed");
    require(throws(logits_with({{8, std::numeric_limits<float>::quiet_NaN()}}), kLanguages), "NaN logit");
    require(throws(logits_with({{8, inf}}), kLanguages), "+inf logit");
    require(throws(logits_with({{7, 1.0f}, {9, inf}}), kLanguages), "+inf logit after a finite one");
}

}  // namespace

int main() {
    try {
        picks_the_most_likely_language();
        only_language_tokens_compete();
        probability_is_the_softmax_over_languages();
        order_of_the_list_does_not_matter();
        suppressed_languages_are_skipped();
        single_language();
        invalid_input_is_refused();
    } catch (const std::exception & error) {
        std::cerr << "crisperwhisper_language_selection_test: " << error.what() << "\n";
        return 1;
    }
    std::cout << "crisperwhisper_language_selection_test: ok\n";
    return 0;
}
