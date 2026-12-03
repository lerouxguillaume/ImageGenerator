#include "EnhancementApply.hpp"

#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptMerge.hpp"
#include "../prompt/PromptParser.hpp"

#include <algorithm>

namespace llm {

std::optional<PromptTexts> applyEnhancement(const std::string& launchPositive,
                                            const std::string& currentPositive,
                                            const std::string& currentNegative,
                                            const LLMResponse& response,
                                            const std::string& previousRewrite,
                                            const std::vector<std::string>& modelNegatives) {
    if (!response.ok) return std::nullopt;

    const Prompt launch  = PromptParser::parse(launchPositive, {});
    Prompt       current = PromptParser::parse(currentPositive, currentNegative);
    const Prompt rewrite = PromptParser::parse(response.prompt, response.negative_prompt);
    const Prompt previous = PromptParser::parse(previousRewrite, {});
    const Prompt* previousPtr = previousRewrite.empty() ? nullptr : &previous;

    const auto has = [](const std::vector<std::string>& keys, const std::string& key) {
        return std::find(keys.begin(), keys.end(), key) != keys.end();
    };

    // A new prompt: the negatives earlier answers added belong to another picture.
    std::vector<std::string> added = modelNegatives;
    if (!PromptMerge::continuesRewrite(launch, previousPtr)) {
        std::erase_if(current.negative, [&](const Token& t) {
            return has(added, PromptMerge::tokenKey(t.value));
        });
        added.clear();
    }

    // What this answer adds: its negatives that are not in the field already
    // (one the user typed too stays the user's).
    std::vector<std::string> inField;
    for (const auto& t : current.negative) inField.push_back(PromptMerge::tokenKey(t.value));
    for (const auto& t : rewrite.negative) {
        const std::string key = PromptMerge::tokenKey(t.value);
        if (!key.empty() && !has(inField, key) && !has(added, key)) added.push_back(key);
    }

    const Prompt merged = PromptMerge::mergeRewrite(launch, current, rewrite, previousPtr);
    return PromptTexts{PromptCompiler::compile(merged, ModelType::SDXL),
                       PromptCompiler::compileNegative(merged), std::move(added)};
}

} // namespace llm
