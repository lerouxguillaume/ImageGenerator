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
