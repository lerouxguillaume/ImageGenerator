#include "HiresUpscalerFit.hpp"
#include "../family/ModelFamily.hpp"

#include <algorithm>
#include <cstdio>

namespace upscale {

std::optional<HiresFitQuestion> hiresFitQuestion(const gpu::GpuMemory& card, std::int64_t otherUsedMb,
                                                 ModelType family, const UpscalerInfo& upscaler) {
    if (upscaler.vramMb <= 0) return std::nullopt;
    const std::int64_t other   = std::max<std::int64_t>(otherUsedMb, 0);
    const std::int64_t modelMb = modelfamily::of(family).modelMb;
    if (gpu::fitsBeside(card, other, modelMb, upscaler.vramMb) != gpu::Fit::No) return std::nullopt;

    const auto gb = [](std::int64_t mb) {
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.1f GB", static_cast<double>(mb) / 1024.0);
        return std::string(buf);
    };
    HiresFitQuestion q;
    q.logLine = "Hires upscaler not expected to fit on the GPU: card " + gb(card.totalMb)
              + ", other programs " + gb(other) + ", model " + gb(modelMb)
              + ", upscaler " + gb(upscaler.vramMb) + " - asking";
    q.title = "The upscaler may not fit on the graphics card";
    q.text  = upscaler.name + " needs about " + gb(upscaler.vramMb)
            + " next to the image model (about " + gb(modelMb) + "). The card has "
            + gb(card.totalMb) + (other > 0 ? ", " + gb(other) + " of it used by other programs." : ".")
            + "\nWhen it does not fit the run does not fail, it becomes very slow."
            + "\nOn the processor the upscale step takes one to three minutes instead of a few seconds; "
              "the result is the same. Pixel is the plain resize, for this image only.";
    q.answers = {{"Upscaler on the processor", true, HiresRoute::Cpu},
                 {"Use Pixel this time", false, HiresRoute::Pixel},
                 {"Cancel", false, HiresRoute::Cancel}};
    return q;
}

} // namespace upscale
