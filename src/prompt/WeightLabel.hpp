#pragma once
#include <cmath>
#include <cstdio>
#include <string>

// What a chip under the prompt field adds to its text for a weight: " 1.25×",
// or nothing for a weight of 1. Three significant digits: two cut 1.25 to
// "1.2" and 1.05 to "1" (QA pass 14). Headless (domain_tests).

namespace prompt_chips {

inline std::string weightLabel(float weight) {
    if (std::abs(weight - 1.0f) <= 0.01f) return {};
    char buf[24];
    std::snprintf(buf, sizeof(buf), " %.3g\xc3\x97", static_cast<double>(weight));
    return buf;
}

} // namespace prompt_chips
