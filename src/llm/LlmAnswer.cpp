#include "LlmAnswer.hpp"

#include <cctype>
#include <nlohmann/json.hpp>
#include <string>
#include <utility>

namespace llm {
namespace {

// Forward balanced-brace extractor.
// Starting at startPos (must be '{'), walks forward counting depth while
// respecting quoted strings and escape sequences.  Returns the complete
// substring [startPos, matching '}'] or nullopt if the object is unclosed.
std::optional<std::string> extractJsonObject(const std::string& s, size_t startPos) {
    int  depth    = 0;
    bool inString = false;
    bool escape   = false;
    for (size_t i = startPos; i < s.size(); ++i) {
        const char c = s[i];
        if (escape)                { escape = false; continue; }
        if (c == '\\' && inString) { escape = true;  continue; }
        if (c == '"')              { inString = !inString; continue; }
        if (inString)              { continue; }
        if      (c == '{')         { ++depth; }
        else if (c == '}') {
            if (--depth == 0)
                return s.substr(startPos, i - startPos + 1);
        }
    }
    return std::nullopt;
}

// Some answers carry the negative prompt INSIDE the prompt string:
//   "a knight, ..., negative_prompt: worst quality, blurry"
// (QA pass 8: pasted as is, the positive field then asked for "worst quality").
// Cuts `prompt` at such a marker and returns what followed it.
std::string splitLeakedNegative(std::string& prompt) {
    std::string lower = prompt;
    for (char& c : lower) {
        const auto u = static_cast<unsigned char>(c);
        if (u < 0x80) c = static_cast<char>(std::tolower(u));
    }
    for (const char* marker : {"negative_prompt", "negative prompt"}) {
        const size_t markerLen = std::char_traits<char>::length(marker);
        for (size_t pos = lower.find(marker); pos != std::string::npos;
             pos = lower.find(marker, pos + 1)) {
            // A label, not the words in a sentence: a ':' must follow.
            size_t colon = pos + markerLen;
            while (colon < lower.size()
                   && (lower[colon] == ' ' || lower[colon] == '"' || lower[colon] == '\''))
                ++colon;
            if (colon >= lower.size() || lower[colon] != ':') continue;

            std::string tail = prompt.substr(colon + 1);
            prompt.erase(pos);
            const char* junk = " \t\r\n,;\"'";
            const size_t last = prompt.find_last_not_of(junk);
            prompt.erase(last == std::string::npos ? 0 : last + 1);
            const size_t first = tail.find_first_not_of(junk);
            tail.erase(0, first == std::string::npos ? tail.size() : first);
            const size_t tailLast = tail.find_last_not_of(junk);
            tail.erase(tailLast == std::string::npos ? 0 : tailLast + 1);
            return tail;
        }
    }
    return {};
}

// See parseAnswer() for the accepted shape.
std::optional<LLMResponse> validateSchema(const std::string& candidate) {
    try {
        const auto j = nlohmann::json::parse(candidate);
        if (!j.is_object())                       return std::nullopt;
        if (!j.contains("prompt"))                return std::nullopt;
        if (!j.at("prompt").is_string())          return std::nullopt;
        const bool hasNegative = j.contains("negative_prompt");
        if (hasNegative && !j.at("negative_prompt").is_string()) return std::nullopt;
        std::string p  = j.at("prompt").get<std::string>();
        std::string np = hasNegative ? j.at("negative_prompt").get<std::string>()
                                     : std::string{};
        // A negative written inside the prompt never stays in the positive; it
        // is used as the negative when the answer has no other.
        std::string leaked = splitLeakedNegative(p);
        if (np.empty()) np = std::move(leaked);
        if (p.empty())                            return std::nullopt;
        return LLMResponse{p, np, true, {}};
    } catch (...) {
        // Not the JSON that was asked for: no answer, the caller says so.
        return std::nullopt;
    }
}

} // namespace

std::optional<LLMResponse> parseAnswer(const std::string& raw) {
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] != '{') continue;
        const auto candidate = extractJsonObject(raw, i);
        if (!candidate) continue;
        if (auto r = validateSchema(*candidate))
            return r;  // first valid object wins — do not scan further
    }
    return std::nullopt;
}

} // namespace llm
