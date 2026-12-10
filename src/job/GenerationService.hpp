#pragma once

#include "GenerationJob.hpp"
#include "GenerationProgress.hpp"
#include "JobStatus.hpp"   // JobOutcome
#include "../enum/enums.hpp"
#include "../sd/core/GenerationParams.hpp"
#include "../upscale/UpscalePlan.hpp"
#include "../sd/ort/Detailer.hpp"
#include "../preview/LatentPreview.hpp"
#include "../recolour/RecolourFile.hpp"

#include <atomic>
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

// A contact sheet: files of the gallery side by side in a new file.
struct SheetJob {
    std::vector<std::string> sourcePaths;
    std::string              outputPath;
};

// The Detail action: the faces of one file of the gallery redrawn into a new
// file.
struct DetailJob {
    sd::DetailRequest request;
    bool loraCompatible = true;   // false: the LoRAs of the request are left out
};

// Each run never throws: it returns how the job ended (JobOutcome). Done: the
// file is written. Stopped: the stop token was triggered; what was written
// before the stop stays. Failed: the text of the error, already logged.
class GenerationService {
public:
    JobOutcome run(const GenerationJob& job,
                   GenerationProgress progress,
                   std::stop_token stopToken) const;

    JobOutcome runUpscale(const UpscaleJob& job,
                          GenerationProgress progress,
                          std::stop_token stopToken) const;

    // No model, no steps, no stop.
    JobOutcome runSheet(const SheetJob& job, GenerationProgress progress) const;

    // No model, no steps, no stop.
    JobOutcome runRecolour(const recolour::Request& job, GenerationProgress progress) const;

    // A detail that redraws nothing writes no file and ends as Nothing, with
    // the reason for the user.
    JobOutcome runDetail(const DetailJob& job,
                         GenerationProgress progress,
                         std::stop_token stopToken) const;
};
