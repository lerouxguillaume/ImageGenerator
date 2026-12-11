#pragma once
#include "IPromptEnhancer.hpp"
#include <memory>
#include <string>

// Prompt enhancer backed by a local ONNX-Runtime-GenAI language model.
// Compile with -DUSE_GENAI to enable; without it this class is a no-op stub.
// Recommended model: Phi-3 Mini 4K Instruct (ONNX, cpu-int4-rtn-block-32).
class OrtLlmEnhancer final : public IPromptEnhancer {
public:
    explicit OrtLlmEnhancer(const std::string& modelDir);
    ~OrtLlmEnhancer() override;

    // Stateless prompt transformation — see IPromptEnhancer::transform().
    LLMResponse transform(const LLMRequest& req, std::stop_token stop) override;

    bool isAvailable() const override;

    // Whether this build has the language model's library at all (USE_GENAI):
    // false on the Linux builds, where no folder can be loaded.
    static bool builtIn();

private:
    // PImpl keeps ort_genai.h out of this header so the rest of the project
    // does not need to see it (and compiles cleanly without USE_GENAI).
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
