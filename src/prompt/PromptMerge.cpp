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

bool hasKey(const std::vector<std::string>& keys, const std::string& key) {
    for (const auto& k : keys)
        if (k == key) return true;
    return false;
}

// "forest glade." -> "forest glade": a token that ends a sentence must not be
// followed by ", next token" (it would read "glade., next token").
void dropTrailingPeriod(std::string& s) {
    auto end = s.find_last_not_of(" \t\r\n");
    if (end == std::string::npos || s[end] != '.') return;
    if (end > 0 && s[end - 1] == '.') return;   // "..." is left alone
    s.erase(end);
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

Prompt mergeRewrite(const Prompt& launch, const Prompt& current, const Prompt& rewrite) {
    if (!rewrite.subject || normKey(rewrite.subject->value).empty())
        return merge(current, rewrite);

    Prompt result;
    result.subject  = rewrite.subject;
    result.negative = current.negative;
    mergeTokens(result.negative, rewrite.negative);

    // Keys already in the result, and keys the rewrite was made from.
    std::vector<std::string> seen{normKey(result.subject->value)};
    for (const auto& t : rewrite.positive) {
        const std::string key = normKey(t.value);
        if (key.empty() || hasKey(seen, key)) continue;
        seen.push_back(key);
        result.positive.push_back(t);
    }

    std::vector<std::string> launchKeys;
    if (launch.subject) launchKeys.push_back(normKey(launch.subject->value));
    for (const auto& t : launch.positive) launchKeys.push_back(normKey(t.value));

    // What the user added while the rewrite was being made.
    bool firstAdded = true;
    const auto keepIfAdded = [&](const Token& t) {
        const std::string key = normKey(t.value);
        if (key.empty() || hasKey(launchKeys, key) || hasKey(seen, key)) return;
        if (firstAdded) {
            Token& last = result.positive.empty() ? *result.subject : result.positive.back();
            dropTrailingPeriod(last.value);
            firstAdded = false;
        }
        seen.push_back(key);
        result.positive.push_back(t);
    };
    if (current.subject) keepIfAdded(*current.subject);
    for (const auto& t : current.positive) keepIfAdded(t);

    return result;
}

} // namespace PromptMerge
