#pragma once
#include "GenerationParams.hpp"
#include "SdRun.hpp"
#include "../detail/DetailPlan.hpp"
#include "../detect/DetectorCatalog.hpp"

#include <atomic>
#include <string>

// The detailer: the faces (and hands) of a finished image are found, each is
// redrawn at the model's own size by an inpainting run and laid back in the
// image. The rules are the headless detail::DetailPlan; this file runs the
// detector and the pipeline. docs/10_pipeline/detailer.md
namespace sd {

// The strength of each redraw when nothing else is asked: enough to redraw the
// features, low enough to keep who it is and where they look.
inline constexpr float kDetailStrength = 0.5f;
// No more than this many regions are redrawn in one image.
inline constexpr int kDetailMaxRegions = 8;

struct DetailRequest {
    std::string sourcePath;      // the image to detail
    std::string outputPath;      // the PNG written, when something was redrawn
    std::string modelDir;
    std::string prompt;          // as given to the text encoders: the image's own
    std::string negativePrompt;
    // The settings of the redraws: steps, sampler, schedule, guidance, LoRAs,
    // seed (region i uses seed + i; under 0 = random). Size, source, mask,
    // strength, hires, ControlNet and the number of images are set here.
    GenerationParams     params;
    float                strength   = kDetailStrength;
    detail::Options      what;
    int                  maxRegions = kDetailMaxRegions;
    detect::DetectorInfo detector;   // a pose detector: it gives the points of faces and hands
    // Set: the source with the boxes found and their areas drawn is written
    // there, to look at what the detector saw.
    std::string          boxesPath;
    // With boxesPath: stop there. Nothing is redrawn and no model is loaded.
    bool                 boxesOnly = false;
};

struct DetailOutcome {
    int  faces        = 0;   // found
    int  hands        = 0;
    int  facesRedrawn = 0;
    int  handsRedrawn = 0;
    bool stopped      = false;
    bool written() const { return !stopped && facesRedrawn + handsRedrawn > 0; }
};

// Where the progress of a detail goes besides the hooks of a run; each may be
// null. The hooks' step counter counts the steps of the redraw in progress.
struct DetailProgress {
    std::atomic<int>* region      = nullptr;   // 1-based, among those redrawn
    std::atomic<int>* regionTotal = nullptr;   // how many will be redrawn; set once they are found
    std::atomic<int>* stepTotal   = nullptr;   // denoising steps of one redraw
};

// Runs the detector on the CPU, then one inpainting run per region with the
// model loaded once. A region whose area would not be shown enlarged to the
// model is left as it is. The file is written only when at least one region was
// redrawn; it carries the source's generation data with a "detail" entry added
// (gallery::GenerationRecord::Detail). Outside the redrawn regions the pixels
// are the source's own.
// Must not run while a generation does: both go through the one generation
// thread. Throws std::runtime_error on a file, a detector or a model it cannot
// use, and lets the pipeline's errors through.
// `hooks.currentImage` is not used: `progress.region` says which region is on.
DetailOutcome detailFile(const DetailRequest& request, const RunHooks& hooks = {},
                         DetailProgress progress = {});

} // namespace sd
