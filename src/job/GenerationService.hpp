#pragma once

#include "GenerationJob.hpp"
#include "GenerationProgress.hpp"
#include "ImageJobs.hpp"
#include "JobStatus.hpp"   // JobOutcome
#include "../enum/enums.hpp"
#include "../sd/core/GenerationParams.hpp"
#include "../sd/ort/Detailer.hpp"
#include "../preview/LatentPreview.hpp"
#include "../recolour/RecolourFile.hpp"
#include "../train/EpochSheet.hpp"

#include <atomic>
#include <stop_token>
#include <string>
#include <vector>

namespace sd { class Pipeline; }

// Each run never throws: it returns how the job ended (JobOutcome). Done: the
// file is written. Stopped: the stop token was triggered; what was written
// before the stop stays. Failed: the text of the error, already logged.
class GenerationService {
public:
    // `pipeline`: the process's one (main()), on which the generations and
    // the details run.
    explicit GenerationService(sd::Pipeline& pipeline) : pipeline_(pipeline) {}

    JobOutcome run(const GenerationJob& job,
                   GenerationProgress progress,
                   std::stop_token stopToken) const;

    JobOutcome runUpscale(const UpscaleJob& job,
                          GenerationProgress progress,
                          std::stop_token stopToken) const;

    // The sheet of a training's files (train::makeEpochSheet): each image a
    // generation; `currentImage` says which, `step` its step. Failed with the
    // words of the sheet's end.
    JobOutcome runEpochSheet(const train::EpochSheetJob& job,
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

    // The step counter counts the upscaler's tiles, then the steps of the pass.
    JobOutcome runSharpen(const SharpenJob& job,
                          GenerationProgress progress,
                          std::stop_token stopToken) const;

private:
    sd::Pipeline& pipeline_;
};
