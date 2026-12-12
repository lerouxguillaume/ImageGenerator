#pragma once
#include "../core/DetailRequest.hpp"
#include "../core/GenerationParams.hpp"
#include "SdRun.hpp"
#include "../../detail/DetailPlan.hpp"
#include "../../detect/DetectorCatalog.hpp"

#include <atomic>
#include <string>

// The detailer: the faces (and hands) of a finished image are found, each is
// redrawn at the model's own size by an inpainting run and laid back in the
// image. The rules are the headless detail::DetailPlan; this file runs the
// detector and the pipeline.
namespace sd {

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
    jobs::Reported<int>* region      = nullptr;   // 1-based, among those redrawn
    jobs::Reported<int>* regionTotal = nullptr;   // how many will be redrawn; set once they are found
    jobs::Reported<int>* stepTotal   = nullptr;   // denoising steps of one redraw
};

class Pipeline;

// Runs the detector on the CPU, then one inpainting run per region on
// `pipeline`, with the model loaded once. A region whose area would not be shown enlarged to the
// model is left as it is. The file is written only when at least one region was
// redrawn; it carries the source's generation data with a "detail" entry added
// (gallery::GenerationRecord::Detail). Outside the redrawn regions the pixels
// are the source's own.
// Each of its runs waits for a generation that runs on `pipeline`: the window
// starts both from the one generation thread. Throws std::runtime_error on a file, a detector or a model it cannot
// use, and lets the pipeline's errors through.
// `hooks.currentImage` is not used: `progress.region` says which region is on.
DetailOutcome detailFile(Pipeline& pipeline, const DetailRequest& request, const RunHooks& hooks = {},
                         DetailProgress progress = {});

} // namespace sd
