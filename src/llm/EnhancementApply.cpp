#include "EnhancementApply.hpp"

#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptMerge.hpp"
#include "../prompt/PromptParser.hpp"

namespace llm {

std::optional<PromptTexts> applyEnhancement(const std::string& launchPositive,
                                            const std::string& currentPositive,
                                            const std::string& currentNegative,
                                            const LLMResponse& response) {
    if (!response.ok) return std::nullopt;

    const Prompt launch  = PromptParser::parse(launchPositive, {});
    const Prompt current = PromptParser::parse(currentPositive, currentNegative);
    const Prompt rewrite = PromptParser::parse(response.prompt, response.negative_prompt);
    const Prompt merged  = PromptMerge::mergeRewrite(launch, current, rewrite);
    return PromptTexts{PromptCompiler::compile(merged, ModelType::SDXL),
                       PromptCompiler::compileNegative(merged)};
}

} // namespace llm
