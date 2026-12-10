#pragma once
// Where a running job reports its progress: pointers handed down to the
// pipeline, the upscaler and the detailer, which write through them from the
// worker thread. Each run of GenerationService uses only the ones it has a use
// for; a null pointer is not written. JobStatus::progress() gives the full set.
#include "../enum/enums.hpp"
#include "../preview/LatentPreview.hpp"

#include <atomic>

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
