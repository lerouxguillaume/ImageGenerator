#pragma once
// An image opened in Create: what its generation data asks of a run beside the
// prompt, the model, the LoRAs, the guide and the regions, so that Generate
// makes that image again. Create has no control for a part of it (a sampler, a
// size without a name, a pass of other figures than its own): that part is
// "given" by the image. It is shown with a cross each, counts in every run, and
// stays until it is crossed or another image is opened. Nothing of an image
// counts without being seen. Headless.
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/RecordSummary.hpp"
#include "../models/ModelSelection.hpp"
#include "../sd/core/GenerationParams.hpp"
#include "../size/ImageSize.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace create {

struct Sampling {
    Sampler       sampler  = GenerationParams{}.sampler;
    NoiseSchedule schedule = GenerationParams{}.schedule;
    bool operator==(const Sampling&) const = default;
};

struct Given {
    std::optional<imagesize::Size> size;       // one that has no name
    std::optional<Sampling>        sampling;   // not the one of every run
    float                          negativeGuidance = 0.0f;   // 0: the guidance
    float                          rescale          = 0.0f;
    std::optional<HiresConfig>     pass;       // not the one of "Sharpen during the run"
    float                          regionBase = 0.0f;   // the prompt alone, over the regions
    bool operator==(const Given&) const = default;

    // What is shown of it: its name, which drop() takes, and its words.
    struct Item {
        std::string id;
        std::string text;
        bool operator==(const Item&) const = default;
    };
    std::vector<Item> items() const;
    // False: there is no such part.
    bool drop(std::string_view id);
};

struct Opened {
    std::optional<imagesize::Size> size;   // of a name; none: given's, or the one of Create stays
    int                            steps    = 1;
    float                          guidance = 0.0f;
    std::optional<std::int64_t>    seed;
    bool                           sharpens = false;
    Given                          given;
    // One sentence per thing that could not be put back, after the plan's.
    std::vector<std::string>       notes;
};

// `plan`: planReuse's, for the model now selected, which is `model`.
// `promptNow`: what that model would be given for the prompt put back.
// `cardMb`: the card's memory, which Create's own pass goes by.
Opened openedOf(const gallery::GenerationRecord& record, const gallery::ReusePlan& plan, const models::Entry& model,
                const std::string& promptNow, const std::vector<upscale::UpscalerInfo>& upscalers, long long cardMb);

}  // namespace create
