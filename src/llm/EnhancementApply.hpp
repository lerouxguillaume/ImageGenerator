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
// `currentPositive` / `currentNegative` are the fields AS THEY ARE NOW, not as
// they were when the enhancement was launched: the result is merged into the
// current text (PromptMerge), so whatever the user typed meanwhile is kept.
//
// nullopt for a failed response: the caller must leave both fields untouched
// and report `response.error`. A failure never contributes any text.
std::optional<PromptTexts> applyEnhancement(const std::string& currentPositive,
                                            const std::string& currentNegative,
                                            const LLMResponse& response);

} // namespace llm
