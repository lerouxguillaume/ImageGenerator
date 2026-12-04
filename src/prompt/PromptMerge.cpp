#include "PromptMerge.hpp"

#include <cctype>
#include <string>
#include <vector>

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

// normKey without a final period: "high quality." and "high quality" are the
// same token (mergeRewrite drops the period of a token it appends after).
std::string looseKey(const std::string& s) {
    std::string k = normKey(s);
    dropTrailingPeriod(k);
    return normKey(k);
}

// True when `words` occurs in `text` as whole words ("red" is not in "adorned").
bool containsWords(const std::string& text, const std::string& words) {
    const auto isWordChar = [](char c) {
        const auto u = static_cast<unsigned char>(c);
        return u >= 0x80 || std::isalnum(u) != 0;
    };
    for (size_t pos = text.find(words); pos != std::string::npos; pos = text.find(words, pos + 1)) {
        const size_t end = pos + words.size();
        const bool startOk = pos == 0 || !isWordChar(text[pos - 1]);
        const bool endOk   = end == text.size() || !isWordChar(text[end]);
        if (startOk && endOk) return true;
    }
    return false;
}

} // namespace

namespace PromptMerge {

Prompt merge(const Prompt& base, const Prompt& patch) {
    Prompt result = base;
    result.blocks.clear();   // the cut does not survive a change of the token list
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

std::string tokenKey(const std::string& value) { return normKey(value); }

bool continuesRewrite(const Prompt& launch, const Prompt* previousRewrite) {
    if (!previousRewrite || !previousRewrite->subject) return false;
    const std::string subjectKey = looseKey(previousRewrite->subject->value);
    if (launch.subject && looseKey(launch.subject->value) == subjectKey) return true;
    for (const auto& t : launch.positive)
        if (looseKey(t.value) == subjectKey) return true;
    return false;
}

Prompt mergeRewrite(const Prompt& launch, const Prompt& current, const Prompt& rewrite,
                    const Prompt* previousRewrite) {
    if (!rewrite.subject || normKey(rewrite.subject->value).empty())
        return merge(current, rewrite);

    Prompt result;
    result.subject  = rewrite.subject;
    result.negative = current.negative;
    mergeTokens(result.negative, rewrite.negative);

    // Keys already in the result.
    std::vector<std::string> seen{looseKey(result.subject->value)};
    for (const auto& t : rewrite.positive) {
        const std::string key = looseKey(t.value);
        if (key.empty() || hasKey(seen, key)) continue;
        seen.push_back(key);
        result.positive.push_back(t);
    }

    std::vector<std::string> launchKeys;
    if (launch.subject) launchKeys.push_back(looseKey(launch.subject->value));
    for (const auto& t : launch.positive) launchKeys.push_back(looseKey(t.value));

    // What the rewrite replaces. Without a previous rewrite: the whole launch
    // text. With one that the launch text still starts from: only the part of
    // the launch text that came from it, so what the user typed since then is
    // not the model's to drop. A launch text that no longer holds the previous
    // rewrite's subject is a new prompt, replaced as a whole.
    std::vector<std::string> replaced = launchKeys;
    if (continuesRewrite(launch, previousRewrite)) {
        std::vector<std::string> previousKeys{looseKey(previousRewrite->subject->value)};
        for (const auto& t : previousRewrite->positive)
            previousKeys.push_back(looseKey(t.value));
        std::erase_if(replaced,
                      [&](const std::string& k) { return !hasKey(previousKeys, k); });
    }

    // The rewrite as one text, to find a typed token it took up in a sentence.
    std::string rewriteText = looseKey(result.subject->value);
    for (const auto& t : result.positive) rewriteText += " , " + looseKey(t.value);

    // What the user added: while the rewrite was being made, or since the
    // previous one.
    bool firstAdded = true;
    const auto keepIfAdded = [&](const Token& t) {
        const std::string key = looseKey(t.value);
        if (key.empty() || hasKey(replaced, key)) return;
        if (hasKey(seen, key)) {
            // The rewrite has it too: the user's weight is still the user's.
            if (t.weight != 1.0f) {
                if (looseKey(result.subject->value) == key) result.subject->weight = t.weight;
                for (auto& r : result.positive)
                    if (looseKey(r.value) == key) r.weight = t.weight;
            }
            return;
        }
        // Unweighted words the rewrite worked into a sentence are not repeated.
        if (t.weight == 1.0f && containsWords(rewriteText, key)) return;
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
