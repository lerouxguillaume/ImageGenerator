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

    // The library's own shutdown (OgaShutdown), once, before the process ends
    // and after every OrtLlmEnhancer is gone. Without it the library's globals
    // go at static destruction in no set order, and a process in which an LLM
    // had run on the card crashed at every close (access violation in
    // onnxruntime_providers_cuda.dll; QA pass 35b and its tries of 2026-12-12:
    // 4 closes of 4 with a CUDA LLM folder, none of 5 with a processor one).
    // Nothing when no model was ever asked for, or in a build without the LLM.
    static void shutdownLibrary();

private:
    // PImpl keeps ort_genai.h out of this header so the rest of the project
    // does not need to see it (and compiles cleanly without USE_GENAI).
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
