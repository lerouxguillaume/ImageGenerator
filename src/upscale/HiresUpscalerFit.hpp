#pragma once
// Hires mode "Upscaler": the upscaler runs with the image model loaded. When it
// is not expected to fit on the card, the user decides before anything starts.
// This is that question: whether it is asked, its words and its answers; the
// window shows it. Headless.
#include "UpscalePlan.hpp"
#include "../enum/enums.hpp"
#include "../gpu/GpuMemory.hpp"

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace upscale {

// Where the hires upscaler of a run goes. Ask: not decided yet (the question
// may come); Cpu and Pixel are the user's answers; Cancel: no run.
enum class HiresRoute { Ask, Cpu, Pixel, Cancel };

struct HiresFitQuestion {
    std::string title;
    std::string text;
    std::string logLine;   // the figures the question comes from
    struct Answer {
        std::string label;
        bool        primary = false;   // the recommended one
        HiresRoute  route   = HiresRoute::Cancel;
    };
    std::vector<Answer> answers;   // in the order shown
};

// The question for a run of this family with this upscaler, or nothing: the
// upscaler fits beside the model (gpu::fitsBeside, the model's peak from its
// ModelFamily), no card is detected, or the upscaler has no memory figure.
// `otherUsedMb`: what the card holds apart from this app's model.
std::optional<HiresFitQuestion> hiresFitQuestion(const gpu::GpuMemory& card, std::int64_t otherUsedMb,
                                                 ModelType family, const UpscalerInfo& upscaler);

} // namespace upscale
