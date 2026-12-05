#pragma once

#include "../enum/enums.hpp"
#include "../sd/GenerationParams.hpp"
#include "../upscale/UpscalePlan.hpp"
#include "../preview/LatentPreview.hpp"

#include <atomic>
#include <functional>
#include <stop_token>
#include <string>
#include <vector>

struct GenerationJob {
    std::string prompt;
    std::string negativePrompt;
    std::string outputPath;
    GenerationParams params;
    std::string modelDir;
    bool loraCompatible = true;
};

// The Upscale action: one file of the gallery enlarged into a new file.
struct UpscaleJob {
    std::string           sourcePath;
    std::string           outputPath;
    upscale::UpscalerInfo upscaler;
    int                   scale = 4;   // 1 to the upscaler's own
};

struct GenerationProgress {
    std::atomic<int>*              step         = nullptr;
    // Denominator of `step` when the settings do not give it: the number of
    // tiles of an upscale. 0 = not known yet. Unused by a generation.
    std::atomic<int>*              stepTotal    = nullptr;
    std::atomic<int>*              currentImage = nullptr;
    std::atomic<GenerationStage>*  stage        = nullptr;
    // The image forming, a frame per denoising step; emptied when the run
    // ends. Unused by an upscale.
    preview::Slot*                 preview      = nullptr;
};

struct GenerationResult {
    std::vector<std::string> rawPaths;
};

struct GenerationCallbacks {
    std::function<void(GenerationResult)> onResult;
    std::function<void(std::string)>      onError;
};

class GenerationService {
public:
    void run(const GenerationJob& job,
             GenerationProgress progress,
             GenerationCallbacks callbacks,
             std::stop_token stopToken) const;

    // Same contract as run(): never throws, errors go through onError. A stop
    // request ends it without a result and without an error.
    void runUpscale(const UpscaleJob& job,
                    GenerationProgress progress,
                    GenerationCallbacks callbacks,
                    std::stop_token stopToken) const;
};
