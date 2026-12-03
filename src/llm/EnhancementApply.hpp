#pragma once
// Applying an enhancement result to the prompt fields. Headless (prompt DSL
// only), so the rules are covered by the domain tests.
#include "IPromptEnhancer.hpp"
#include <optional>
#include <string>

namespace llm {

struct PromptTexts {
    std::string positive;
    std::string negative;
};

// New text for the two prompt fields once `response` arrives.
//
// `launchPositive` is the positive text the enhancer was given;
// `currentPositive` / `currentNegative` are the fields AS THEY ARE NOW.
//
// Positive: the answer is a rewrite of `launchPositive`, so it replaces it
// (adding it to the text it rewrote made the prompt grow on every Enhance).
// What the user added to the field meanwhile is kept, after the answer.
// `previousRewrite` is the positive answer of the last enhancement applied to
// this field (empty: none). With it, what the user typed since that answer is
// kept as well when the new answer leaves it out.
// Negative: the answer is merged into the current negative; an empty one
// leaves it unchanged. See PromptMerge::mergeRewrite().
//
// nullopt for a failed response: the caller must leave both fields untouched
// and report `response.error`. A failure never contributes any text.
std::optional<PromptTexts> applyEnhancement(const std::string& launchPositive,
                                            const std::string& currentPositive,
                                            const std::string& currentNegative,
                                            const LLMResponse& response,
                                            const std::string& previousRewrite = {});

} // namespace llm
