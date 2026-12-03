#pragma once
// Applying an enhancement result to the prompt fields. Headless (prompt DSL
// only), so the rules are covered by the domain tests.
#include "IPromptEnhancer.hpp"
#include <optional>
#include <string>
#include <vector>

namespace llm {

inline constexpr int kMaxNegativeWords = 4;

struct PromptTexts {
    std::string positive;
    std::string negative;
    // Negatives the enhancer has added to the field since the last new prompt
    // (comparison keys). The caller keeps it and passes it to the next call.
    std::vector<std::string> modelNegatives;
    // Negatives of the answer that were left out (see below), as the model
    // wrote them. For the log.
    std::vector<std::string> droppedNegatives;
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
// A negative of the answer is left out when it is a sentence (more than
// kMaxNegativeWords words) or names the subject (shares a word with the
// subject of `launchPositive`, the text before its first comma; words under 3
// letters and a few link words do not count): small models sometimes describe
// a bad version of the subject, which puts the subject in the negative. The
// negatives already in the field are never filtered.
// `modelNegatives` is PromptTexts::modelNegatives of the previous call. When
// `launchPositive` is a new prompt (it no longer holds `previousRewrite`'s
// subject), those negatives were made for another picture: they are removed
// from the field before the answer's are merged. Negatives typed by hand stay,
// and the same prompt enhanced again keeps adding up.
//
// nullopt for a failed response: the caller must leave both fields untouched
// and report `response.error`. A failure never contributes any text.
std::optional<PromptTexts> applyEnhancement(const std::string& launchPositive,
                                            const std::string& currentPositive,
                                            const std::string& currentNegative,
                                            const LLMResponse& response,
                                            const std::string& previousRewrite = {},
                                            const std::vector<std::string>& modelNegatives = {});

} // namespace llm
