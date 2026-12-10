#pragma once
#include "Prompt.hpp"

#include <algorithm>
#include <string>
#include <vector>

// A model's quality boosters (config.json, `qualityBoosters`) added to a
// prompt as plain tokens at the end, each only when the prompt does not have
// it already.
inline void injectBoosters(Prompt& dsl, const std::vector<std::string>& boosters) {
    for (const auto& booster : boosters) {
        const bool inSubject  = dsl.subject && dsl.subject->value == booster;
        const bool inPositive = std::any_of(dsl.positive.begin(), dsl.positive.end(),
                                            [&](const Token& t) { return t.value == booster; });
        if (!inSubject && !inPositive) dsl.positive.push_back({booster, 1.0f});
    }
}

// The boosters injectBoosters would add to `typed`, in their order: for a
// prompt that is kept as the string it was given (the command line).
inline std::vector<std::string> boostersToAdd(const Prompt& typed, const std::vector<std::string>& boosters) {
    Prompt boosted = typed;
    injectBoosters(boosted, boosters);
    std::vector<std::string> added;
    for (std::size_t i = typed.positive.size(); i < boosted.positive.size(); ++i)
        added.push_back(boosted.positive[i].value);
    return added;
}
