#pragma once
// Sharpen detail: the second pass of a hires run given to a finished image.
// The request from the image's generation data: its model, its prompts, its
// settings, its LoRAs and its seed, so that an image made by a plain run comes
// out as that run with the hires pass on. One statement for the window
// (whether it is offered, why not, at what size, then the job) and the
// `sharpen` command. Headless: nothing is read from disk here.
#include "../gallery/ImageMetadata.hpp"
#include "../models/ModelSelection.hpp"
#include "../sd/core/SharpenRequest.hpp"
#include "../size/RunPlan.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <optional>
#include <string>
#include <vector>

namespace sharpen {

// What the image's names are looked for in, and what decides the size.
struct Installed {
    std::vector<models::Entry>           models;
    std::vector<std::string>             loras;      // the files of the LoRA folder
    // The upscaler in use: it enlarges the image. None: the plain resize.
    std::optional<upscale::UpscalerInfo> upscaler = std::nullopt;
    long long                            cardMb = 0;   // the card's whole memory, 0 = not known
};

struct FromRecord {
    // Why the image cannot be sharpened, as the window says it; "" when it
    // can, and the rest is then whole.
    std::string        whyNot;
    sd::SharpenRequest request;
    imagesize::Size    size;   // of the image it makes
};

// `record`: the image's generation data; null when it has none. Not offered
// for an image that had its second pass, or was enlarged since; nor for one
// of which only a painted area was redrawn, whose prompt can be that area's.
FromRecord requestFromRecord(const gallery::GenerationRecord* record, const Installed& installed,
                             std::string sourcePath = {}, std::string outputPath = {});

// "Sharpen during the run": the pass each image of a run of that size is
// given, by the latent. Off when no pass of that size would do.
HiresConfig duringRun(imagesize::Size size, ModelType family, long long cardMb);

}  // namespace sharpen
