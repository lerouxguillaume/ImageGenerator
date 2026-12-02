#pragma once
#include "../enum/enums.hpp"
#include <stop_token>
#include <string>
#include <utility>

// Stateless prompt transformation request / response.
// Used by transform() to apply an instruction to a prompt without conversation history.
struct LLMRequest {
    std::string prompt;
    std::string instruction; // e.g. "make it cinematic"; empty → generic quality improvement
    ModelType   model;       // SD15 or SDXL — drives output style guidance
    float       strength;    // 0.0–1.0: how strongly to apply the transformation
};

struct LLMResponse {
    std::string prompt;
    std::string negative_prompt;
    // false: the enhancement did not produce a usable result. `prompt` and
    // `negative_prompt` are then meaningless and must not be applied — a failure
    // used to return the original prompt plus a canned negative, which was merged
    // into the user's negative prompt as if the model had written it.
    bool        ok = true;
    std::string error;       // short, user-facing reason when !ok

    static LLMResponse failure(std::string why) { return {{}, {}, false, std::move(why)}; }
};

// Pure interface for prompt enhancement. Implementations may use an LLM,
// a rules-based expander, or be a no-op. The controller holds one instance
// and calls enhance() on a background thread; swap implementations via config.
class IPromptEnhancer {
public:
    virtual ~IPromptEnhancer() = default;

    // Stateless prompt transformation: applies an instruction (e.g. "make it cinematic")
    // to a prompt and returns a transformed prompt + negative prompt as JSON.
    // No conversation history is maintained; each call is independent.
    // Called from a background thread — must be thread-safe.
    // `stop` is checked between generated tokens: once requested, transform()
    // returns a failure promptly (closing the app must not wait for a full
    // generation). A default-constructed token never stops.
    virtual LLMResponse transform(const LLMRequest& req, std::stop_token stop) = 0;

    // Returns true if this enhancer has a model loaded and can do real work.
    virtual bool isAvailable() const = 0;
};
