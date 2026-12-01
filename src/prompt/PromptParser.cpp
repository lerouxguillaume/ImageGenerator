#include "PromptParser.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <sstream>
#include <cstdlib>

namespace {

// Upper bound for an explicit (token:weight). Matches the pipeline-side clamp
// in SdTextEncoder.cpp::parseWeightedPrompt.
constexpr float kMaxTokenWeight = 2.0f;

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
        const std::string inner = s.substr(1, s.size() - 2);
        const auto colon = inner.rfind(':');
        if (colon != std::string::npos) {
            // Spelled-out non-finite weights are recognised by hand: whether
            // stof parses "nan"/"inf" depends on the C runtime (glibc does, the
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
                // stof accepts "nan"/"inf"/negatives; an unbounded weight is
                // multiplied straight into the text embeddings (NaN image).
                if (std::isfinite(w))
                    return {inner.substr(0, colon), std::clamp(w, 0.0f, kMaxTokenWeight)};
                // "(text:nan)" / "(text:inf)": a weight was meant — drop it rather
                // than feeding the literal ":nan" to the tokenizer.
                return {inner.substr(0, colon), 1.0f};
            } catch (...) {}
        }
        return {inner, 1.1f}; // bare (text) → A1111 convention weight
    }
    return {s, 1.0f};
}

} // namespace

namespace PromptParser {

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
