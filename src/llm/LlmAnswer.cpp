#include "LlmAnswer.hpp"

#include <nlohmann/json.hpp>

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

// See parseAnswer() for the accepted shape.
std::optional<LLMResponse> validateSchema(const std::string& candidate) {
    try {
        const auto j = nlohmann::json::parse(candidate);
        if (!j.is_object())                       return std::nullopt;
        if (!j.contains("prompt"))                return std::nullopt;
        if (!j.at("prompt").is_string())          return std::nullopt;
        const bool hasNegative = j.contains("negative_prompt");
        if (hasNegative && !j.at("negative_prompt").is_string()) return std::nullopt;
        const std::string p  = j.at("prompt").get<std::string>();
        const std::string np = hasNegative ? j.at("negative_prompt").get<std::string>()
                                           : std::string{};
        if (p.empty())                            return std::nullopt;
        return LLMResponse{p, np, true, {}};
    } catch (...) {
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
