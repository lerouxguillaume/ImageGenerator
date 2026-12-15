#pragma once
// Vary: one more image with the settings an image was made with and another
// seed. The job's request from the image's generation data, whatever the
// panel holds; jobbuilder::build() makes the job of it, as of every other.
// What it makes is what `generate --from-image` does with that seed.
// Headless: nothing is read from disk here.
#include "GenerationJobBuilder.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../models/ModelSelection.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vary {

struct FromRecord {
    // Why the image cannot be varied, as the window says it; "" when it can,
    // and `request` is then whole.
    std::string         whyNot;
    jobbuilder::Request request;
};

// `record`: the image's generation data; null when it has none. `models`, the
// installed ones; `loras`: the files of the LoRA folder. Not offered without
// the image's own model and LoRAs, for an image made from another one or with
// a ControlNet (their pictures are recorded by name only), and for one
// sharpened with an upscaler (until Sharpen detail, roadmap_ui.md, step 4).
FromRecord requestFromRecord(const gallery::GenerationRecord* record, const std::vector<models::Entry>& models,
                             const std::vector<std::string>& loras, std::int64_t seed, std::string outputPath);

}  // namespace vary
