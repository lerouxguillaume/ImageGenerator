#pragma once
#include <optional>
#include <string>
#include <vector>

struct Token {
    std::string value;
    float       weight = 1.0f;
    bool operator==(const Token&) const = default;
};

// One block of a prompt written in blocks (Character, Outfit, ...): its name and
// how many of the positive tokens belong to it. See PromptBlocks.hpp.
struct PromptBlock {
    std::string name;
    int         count = 0;
    bool operator==(const PromptBlock&) const = default;
};

struct Prompt {
    std::optional<Token> subject;
    std::vector<Token>   positive;
    std::vector<Token>   negative;
    // Empty: a classic prompt. Otherwise how `subject` + `positive`, taken in
    // order as one list, are cut into blocks. The flat list stays the prompt:
    // whatever ignores the cut (compiler, merge) reads the same prompt.
    std::vector<PromptBlock> blocks;
    bool operator==(const Prompt&) const = default;

    // Nothing to draw was written: no word in the prompt itself (the negative
    // does not count). The window offers no run of such a prompt.
    bool saysNothing() const { return !subject && positive.empty(); }
};
