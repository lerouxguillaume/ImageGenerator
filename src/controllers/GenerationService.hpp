#pragma once

#include "GenerationJob.hpp"
#include "../enum/enums.hpp"
#include "../sd/GenerationParams.hpp"
#include "../upscale/UpscalePlan.hpp"
#include "../sd/Detailer.hpp"
#include "../preview/LatentPreview.hpp"
#include "../recolour/RecolourFile.hpp"

#include <atomic>
#include <functional>
#include <stop_token>
#include <string>
#include <vector>

// The Upscale action: one file of the gallery enlarged into a new file.
struct UpscaleJob {
    std::string           sourcePath;
    std::string           outputPath;
    upscale::UpscalerInfo upscaler;
    int                   scale = 4;   // 1 to the upscaler's own
};

// A contact sheet: files of the gallery side by side in a new file
// (docs/10_pipeline/contact_sheet.md).
struct SheetJob {
    std::vector<std::string> sourcePaths;
    std::string              outputPath;
};

// The Detail action: the faces of one file of the gallery redrawn into a new
// file (docs/10_pipeline/detailer.md).
struct DetailJob {
    sd::DetailRequest request;
    bool loraCompatible = true;   // false: the LoRAs of the request are left out
};

struct GenerationProgress {
    std::atomic<int>*              step         = nullptr;
    // Denominator of `step` when the settings do not give it: the number of
    // tiles of an upscale. 0 = not known yet. Unused by a generation.
    std::atomic<int>*              stepTotal    = nullptr;
    std::atomic<int>*              currentImage = nullptr;
    // A detail: how many faces will be redrawn (currentImage says which is
    // on). 0 until they are found.
    std::atomic<int>*              imageTotal   = nullptr;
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
    // The job ended with nothing to show and no error (a detail that found no
    // face): a title and a sentence for the user.
    std::function<void(std::string, std::string)> onNothing;
};

class GenerationService {
public:
    void run(const GenerationJob& job,
             GenerationProgress progress,
             const GenerationCallbacks& callbacks,
             std::stop_token stopToken) const;

    // Same contract as run(): never throws, errors go through onError. A stop
    // request ends it without a result and without an error.
    void runUpscale(const UpscaleJob& job,
                    GenerationProgress progress,
                    const GenerationCallbacks& callbacks,
                    std::stop_token stopToken) const;

    // Same contract. No model, no steps.
    void runSheet(const SheetJob& job,
                  GenerationProgress progress,
                  const GenerationCallbacks& callbacks) const;

    // Same contract. No model, no steps (docs/10_pipeline/recolour.md).
    void runRecolour(const recolour::Request& job,
                     GenerationProgress progress,
                     const GenerationCallbacks& callbacks) const;

    // Same contract. A detail that redraws nothing writes no file and ends
    // through onNothing.
    void runDetail(const DetailJob& job,
                   GenerationProgress progress,
                   const GenerationCallbacks& callbacks,
                   std::stop_token stopToken) const;
};
