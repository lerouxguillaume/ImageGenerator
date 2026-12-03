#pragma once
// Reading the enhancer model's raw output. Headless (JSON only), so the rules
// are covered by the domain tests.
#include "IPromptEnhancer.hpp"
#include <optional>
#include <string>

namespace llm {

// The first JSON object in `raw` that is a usable answer:
//   - "prompt": a non-empty string (required)
//   - "negative_prompt": a string (optional, may be empty)
//   - any other key is ignored
// A `negative_prompt:` label inside the prompt string ends the prompt there;
// what follows becomes the negative when the answer has none of its own.
// nullopt when there is none; the caller reports a failure, never a made-up
// answer.
//
// "First" is right: the assistant turn is pre-filled with '{', so the model
// cannot write a preamble before the object, and stopping at the first valid
// one ignores whatever it appended after it.
//
// A missing negative means "no change to the negative prompt": small models
// often answer with the positive prompt alone (QA pass 4). Extra keys are
// ignored rather than refused: the same models sometimes add "style",
// "lighting", ... next to a perfectly good prompt, and refusing those answers
// made Enhance fail on the same input every time (QA pass 7, C2).
std::optional<LLMResponse> parseAnswer(const std::string& raw);

} // namespace llm
