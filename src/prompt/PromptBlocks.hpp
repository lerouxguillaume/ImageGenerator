#pragma once
#include "Prompt.hpp"
#include <array>
#include <cstddef>
#include <string>

// A prompt written in blocks: one text per part of the picture instead of one
// long line. The blocks are a cut of the prompt's flat token list
// (Prompt::blocks), so a prompt in blocks compiles to the same string as the
// classic prompt made of the block texts joined in order.
// docs/85_prompt/prompt_dsl.md
namespace prompt_blocks {

inline constexpr std::size_t kCount = 6;
// Order of the fields and of the compiled string. CLIP reads 75 tokens: what
// comes last is cut first.
inline constexpr std::array<const char*, kCount> kNames =
    {"character", "outfit", "pose", "scene", "lighting", "style"};
inline constexpr std::array<const char*, kCount> kLabels =
    {"Character", "Outfit", "Pose", "Scene", "Lighting", "Style"};

using Texts = std::array<std::string, kCount>;

// The prompt of six block texts (each a comma-separated list, weights as in a
// classic prompt) and the negative text. All six blocks are recorded, the
// empty ones with a count of 0.
Prompt fromTexts(const Texts& texts, const std::string& negative);

// Whether `p` carries a usable cut: known names in the order of kNames, none
// twice, counts that add up to the token list. An empty cut is not one.
bool valid(const Prompt& p);

// The six texts of a prompt with a valid cut (empty texts otherwise).
Texts toTexts(const Prompt& p);

// The block texts as one classic prompt text: the non-empty ones, joined.
std::string join(const Texts& texts);

} // namespace prompt_blocks
