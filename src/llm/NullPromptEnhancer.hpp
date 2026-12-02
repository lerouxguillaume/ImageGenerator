#pragma once
#include "IPromptEnhancer.hpp"

// Passthrough enhancer used when enhancement is disabled or no model is loaded.
class NullPromptEnhancer final : public IPromptEnhancer {
public:
    LLMResponse transform(const LLMRequest&, std::stop_token) override {
        return LLMResponse::failure("prompt enhancement is not available");
    }

    bool isAvailable() const override { return false; }
};
