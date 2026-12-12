#pragma once
// What the passes of one run share besides the model: where progress goes,
// how the run is cancelled, and the noise schedule of a pass.
#include "../../enum/enums.hpp"
#include "../../failure/Notes.hpp"
#include "../../preview/LatentPreview.hpp"
#include "../../job/Reported.hpp"
#include <atomic>
#include <stop_token>
#include <vector>

namespace sd {

// Progress out, cancel in. Every pointer may be null (headless runs pass few).
struct RunHooks {
    jobs::Reported<int>*             progressStep = nullptr;  // +1 after each denoising step
    jobs::Reported<int>*             currentImage = nullptr;  // 1-based index of the image being made
    jobs::Reported<GenerationStage>* stage        = nullptr;  // phase shown by the window
    std::stop_token               stopToken{};
    preview::Slot*                preview      = nullptr;  // the image forming, a frame per step
    failure::Notes*               notes        = nullptr;  // what a run that succeeds has to tell the user

    void setStage(GenerationStage s) const { if (stage) stage->store(s); }
    void stepDone() const { if (progressStep) progressStep->fetch_add(1); }
    void startImage(int oneBased) const {
        if (currentImage) currentImage->store(oneBased);
        if (progressStep) progressStep->store(0);
        if (preview) preview->clear();
    }
    // The clean image estimated at a step (4 planes of w * h, as the UNet
    // works on them), for the live preview. Does nothing without a slot.
    void showEstimate(const std::vector<float>& latent, int w, int h, ModelType type) const {
        if (preview) preview->put(preview::toFrame(latent, w, h, type));
    }
    bool cancelled() const { return stopToken.stop_requested(); }
};

// The noise levels of one denoising pass (sampling/SdScheduler.hpp) and the sampler
// that goes down them (sampling/SdSampler.hpp).
struct DenoiseSchedule {
    std::vector<float> sigmas;        // steps + 1 values, the last one is 0
    int                steps     = 0;
    int                startStep = 0; // img2img / hires: the pass starts partway down
    Sampler            sampler   = Sampler::DpmPp2M;
};

} // namespace sd
