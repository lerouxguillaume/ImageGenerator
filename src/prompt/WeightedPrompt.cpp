#include "WeightedPrompt.hpp"
#include "PromptParser.hpp"
#include <cmath>

namespace WeightedPrompt {

// ── Prompt pre-processing ─────────────────────────────────────────────────────

// Strip A1111-style <tag:...> directives (e.g. <lora:name:0.8>, <hypernet:...>).
// These are handled outside the text encoder (LoRAs are loaded from config) and
// must be removed before tokenisation — CLIP has no vocabulary for them.
std::string stripAngleBracketTags(const std::string& prompt) {
    std::string out;
    out.reserve(prompt.size());
    size_t i = 0;
    while (i < prompt.size()) {
        if (prompt[i] == '<') {
            size_t end = prompt.find('>', i + 1);
            if (end != std::string::npos) { i = end + 1; continue; }
        }
        out += prompt[i++];
    }
    // Collapse any double-spaces left behind.
    std::string clean;
    clean.reserve(out.size());
    bool lastSpace = false;
    for (char c : out) {
        if (c == ' ') { if (!lastSpace) clean += c; lastSpace = true; }
        else          { clean += c; lastSpace = false; }
    }
    // Trim leading/trailing spaces.
    size_t s = clean.find_first_not_of(' ');
    size_t e = clean.find_last_not_of(' ');
    return (s == std::string::npos) ? "" : clean.substr(s, e - s + 1);
}

// ── Weighted prompt helpers ───────────────────────────────────────────────────

// Parse A1111-style weighted prompt into flat segments.
// "(dark knight:1.4), warrior" → [{"dark knight", 1.4}, {", warrior", 1.0}]
// Bare "(text)" without a colon gets a default 1.1 boost (A1111 convention).
std::vector<WeightedSegment> parseWeightedPrompt(const std::string& prompt) {
    std::vector<WeightedSegment> segs;
    std::string plain;

    for (size_t i = 0; i < prompt.size(); ) {
        if (prompt[i] != '(') { plain += prompt[i++]; continue; }

        if (!plain.empty()) { segs.push_back({plain, 1.0f}); plain.clear(); }

        // Find matching ')'
        int    depth = 1;
        size_t j     = i + 1;
        while (j < prompt.size() && depth > 0) {
            if      (prompt[j] == '(') ++depth;
            else if (prompt[j] == ')') --depth;
            ++j;
        }

        // depth > 0 here means the '(' was never closed: there is no ')' to drop,
        // so take everything to the end instead of eating the last character.
        const bool closed = (depth == 0);
        std::string inner = prompt.substr(i + 1, closed ? j - i - 2 : j - i - 1);
        // Weight syntax is defined once, in PromptParser (GUI and headless agree).
        auto group = PromptParser::splitGroupWeight(inner);
        inner = std::move(group.text);
        const float weight = group.weight;
        segs.push_back({inner, weight});
        i = j;
    }
    if (!plain.empty()) segs.push_back({plain, 1.0f});
    return segs;
}

bool anyWeighted(const std::vector<WeightedSegment>& segs) {
    for (const auto& s : segs)
        if (std::abs(s.weight - 1.0f) >= 1e-4f) return true;
    return false;
}

std::string stripToPlain(const std::vector<WeightedSegment>& segs) {
    std::string result;
    for (const auto& s : segs) result += s.text;
    return result;
}

std::string plainText(const std::string& prompt) {
    return stripToPlain(parseWeightedPrompt(stripAngleBracketTags(prompt)));
}

} // namespace WeightedPrompt
