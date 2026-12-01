#pragma once
#include "Prompt.hpp"
#include <string>

namespace PromptParser {
    // Parse raw positive and negative text into the DSL.
    // Heuristic: first comma-token becomes subject.
    // Invariant: compile(parse(x), SDXL) ≈ x
    Prompt parse(const std::string& positiveRaw, const std::string& negativeRaw = {});

    // The inside of an A1111 "(...)" group, split into its text and weight.
    // This is the single definition of the weight syntax: the DSL parser and
    // the pipeline's text encoder (SdTextEncoder.cpp) both go through it, so a
    // prompt means the same thing in the GUI and in --headless-generate.
    //   "text:1.3"  → {text, 1.3}   (clamped to [0, kMaxTokenWeight])
    //   "text:nan"  → {text, 1.0}   (a weight was meant; non-finite is dropped)
    //   "text"      → {text, 1.1}   (bare group, A1111 convention)
    //   "text:abc"  → {"text:abc", 1.1}  (not a weight: the colon is prompt text)
    struct GroupWeight { std::string text; float weight; };
    GroupWeight splitGroupWeight(const std::string& inner);

    // Upper bound for an explicit (token:weight); it scales the text embeddings.
    inline constexpr float kMaxTokenWeight = 2.0f;
}
