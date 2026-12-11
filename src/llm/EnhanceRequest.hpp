#pragma once
// The request an Enhance gives the language model, the same from the window's
// bar and from the `enhance` command. Headless, covered by the domain tests.
#include "IPromptEnhancer.hpp"

#include <string>
#include <utility>

namespace llm {

// How strongly the LLM rewrites the prompt (LLMRequest::strength; over 0.7 is
// the "strong" wording). Its own constant: it used to be the img2img strength
// slider, which is 1.0 outside an Edit and has nothing to do with the prompt.
inline constexpr float kEnhanceStrength = 1.0f;

// `instruction`: what the user asked for; when empty, `modelHint`, the hint
// the settings keep for the model (ModelCfg::llmHint); when both are empty the
// model does a general improvement.
inline LLMRequest requestFor(std::string prompt, const std::string& instruction,
                             const std::string& modelHint, ModelType family) {
    LLMRequest request;
    request.prompt      = std::move(prompt);
    request.instruction = instruction.empty() ? modelHint : instruction;
    request.model       = family;
    request.strength    = kEnhanceStrength;
    return request;
}

} // namespace llm
