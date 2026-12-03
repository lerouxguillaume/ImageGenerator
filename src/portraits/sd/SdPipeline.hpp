#pragma once
#include "SdTypes.hpp"
#include "../PortraitGeneratorAi.hpp"
#include "../../enum/enums.hpp"
#include <atomic>
#include <stop_token>
#include <string>
#include <vector>

namespace sd {

// Full generation pipeline: model load → text encode → denoise → VAE decode → save.
// Called by PortraitGeneratorAi::generateFromPrompt.
// stopToken: each jthread owns its own stop_source; request_stop() fires SetTerminate()
// immediately via std::stop_callback, with no polling delay.
// stage: if non-null, updated at each pipeline phase so the UI can show meaningful labels.
void runPipeline(const std::string& prompt,
                 const std::string& neg_prompt,
                 const std::string& outputPath,
                 const GenerationParams& params,
                 const std::string& modelDir,
                 std::atomic<int>*             progressStep,
                 std::atomic<int>*             currentImage,
                 std::stop_token               stopToken = {},
                 std::atomic<GenerationStage>* stage     = nullptr);

// Free the cached image model (its ONNX sessions and their VRAM). The next
// runPipeline() loads it again. Must NOT be called while runPipeline() is
// running on another thread: the pipeline holds a reference into the cache.
void releaseLoadedModels();

} // namespace sd