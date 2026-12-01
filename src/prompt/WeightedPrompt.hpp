#pragma once
#include <string>
#include <vector>

// What the text encoder does to a prompt string before tokenizing it. This is
// the path every generation takes — the compiled DSL string from the GUI, and
// the raw --prompt of --headless-generate — so it is kept free of ONNX Runtime
// and covered by the domain tests.
namespace WeightedPrompt {

struct WeightedSegment { std::string text; float weight = 1.0f; };

// Remove A1111 <tag:...> directives (<lora:name:0.8>, ...); CLIP has no
// vocabulary for them.
std::string stripAngleBracketTags(const std::string& prompt);

// "(dark knight:1.4), warrior" → [{"dark knight", 1.4}, {", warrior", 1.0}].
// The inside of each group is split by PromptParser::splitGroupWeight().
std::vector<WeightedSegment> parseWeightedPrompt(const std::string& prompt);

bool anyWeighted(const std::vector<WeightedSegment>& segs);

// Segment texts joined: the string that is tokenized.
std::string stripToPlain(const std::vector<WeightedSegment>& segs);

// stripAngleBracketTags → parseWeightedPrompt → stripToPlain.
std::string plainText(const std::string& prompt);

} // namespace WeightedPrompt
