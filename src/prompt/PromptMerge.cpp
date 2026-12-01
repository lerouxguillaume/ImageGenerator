#include "PromptMerge.hpp"

#include <cctype>
#include <string>

namespace {

// Comparison key for dedup: trimmed + ASCII-lowercased, so "Castle" / " castle"
// do not survive as separate tokens.
std::string normKey(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    std::string k = s.substr(first, last - first + 1);
    for (char& c : k) {
        const auto u = static_cast<unsigned char>(c);
        if (u < 0x80) c = static_cast<char>(std::tolower(u));
    }
    return k;
}

void mergeTokens(std::vector<Token>& base, const std::vector<Token>& patch) {
    for (const auto& pt : patch) {
        const std::string key = normKey(pt.value);
        if (key.empty()) continue;
        bool found = false;
        for (auto& bt : base) {
            if (normKey(bt.value) == key) { bt.weight = pt.weight; found = true; break; }
        }
        if (!found) base.push_back(pt);
    }
}

} // namespace

namespace PromptMerge {

Prompt merge(const Prompt& base, const Prompt& patch) {
    Prompt result = base;
    if (patch.subject && !normKey(patch.subject->value).empty())
        result.subject = patch.subject;
    mergeTokens(result.positive, patch.positive);
    mergeTokens (result.negative, patch.negative);

    // The subject must not also appear in the positive list (it would be
    // emitted twice and grow on every enhance pass).
    if (result.subject) {
        const std::string subjectKey = normKey(result.subject->value);
        std::erase_if(result.positive,
                      [&](const Token& t) { return normKey(t.value) == subjectKey; });
    }
    return result;
}

} // namespace PromptMerge
