#include "PromptParser.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <cstdlib>

namespace {

std::string trim(const std::string& s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

std::vector<std::string> splitComma(const std::string& s) {
    std::vector<std::string> result;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        auto t = trim(tok);
        if (!t.empty())
            result.push_back(std::move(t));
    }
    return result;
}

// Parse A1111 weight syntax: (text:1.3) → {text, 1.3}, (text) → {text, 1.1}, text → {text, 1.0}
Token parseToken(const std::string& s) {
    if (s.size() >= 3 && s.front() == '(' && s.back() == ')') {
        auto g = PromptParser::splitGroupWeight(s.substr(1, s.size() - 2));
        return {std::move(g.text), g.weight};
    }
    return {s, 1.0f};
}

} // namespace

namespace PromptParser {

GroupWeight splitGroupWeight(const std::string& inner) {
    const auto colon = inner.rfind(':');
    if (colon != std::string::npos) {
        // Spelled-out non-finite weights are recognised by hand: whether stof
        // parses "nan"/"inf" depends on the C runtime (glibc does, the
        // MinGW/msvcrt Windows build throws and would fall through to the
        // literal-text path below).
        {
            std::string w = trim(inner.substr(colon + 1));
            if (!w.empty() && (w.front() == '+' || w.front() == '-')) w.erase(0, 1);
            for (char& c : w) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            if (w == "nan" || w == "inf" || w == "infinity")
                return {inner.substr(0, colon), 1.0f};
        }
        try {
            const float w = std::stof(inner.substr(colon + 1));
            // An unbounded weight is multiplied straight into the text
            // embeddings (NaN image), so bound it.
            if (std::isfinite(w))
                return {inner.substr(0, colon), std::clamp(w, 0.0f, kMaxTokenWeight)};
            // "(text:1e999)"-style overflow: a weight was meant — drop it rather
            // than feeding the literal suffix to the tokenizer.
            return {inner.substr(0, colon), 1.0f};
        } catch (...) {}   // NOLINT(bugprone-empty-catch): not a number after the colon, so not a weight
    }
    return {inner, 1.1f}; // bare (text) → A1111 convention weight
}

Prompt parse(const std::string& positiveRaw, const std::string& negativeRaw) {
    Prompt p;

    const auto parts = splitComma(positiveRaw);
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i == 0)
            p.subject = parseToken(parts[0]);
        else
            p.positive.push_back(parseToken(parts[i]));
    }

    for (const auto& s : splitComma(negativeRaw))
        p.negative.push_back(parseToken(s));

    return p;
}

} // namespace PromptParser
