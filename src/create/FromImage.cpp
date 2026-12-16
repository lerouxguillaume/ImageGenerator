#include "FromImage.hpp"

#include "../job/GenerationJobBuilder.hpp"
#include "../job/SharpenJobBuilder.hpp"
#include "../sampling/SdSampler.hpp"
#include "../sd/core/RecordParams.hpp"
#include "../slider/SliderValue.hpp"

#include <algorithm>
#include <cmath>

namespace create {
namespace {

std::string textOf(float value) { return slider::Value::textOf(static_cast<double>(value)); }

// The pass of Create's own tick: the same figures, but for the rounding of a
// scale in the image's data.
bool samePass(const HiresConfig& a, const HiresConfig& b) {
    return a.enabled == b.enabled && a.mode == b.mode && a.steps == b.steps && std::abs(a.scale - b.scale) < 1e-3f
           && std::abs(a.strength - b.strength) < 1e-3f;
}

}  // namespace

std::vector<Given::Item> Given::items() const {
    std::vector<Item> out;
    if (size) out.push_back({"size", "Size " + std::to_string(size->w) + " \xc3\x97 " + std::to_string(size->h)});
    if (sampling) out.push_back({"sampler", sd::samplerLabel(sampling->sampler, sampling->schedule)});
    if (negativeGuidance > 0.0f) out.push_back({"negative", "Negative guidance " + textOf(negativeGuidance)});
    if (rescale > 0.0f) out.push_back({"rescale", "Guidance rescale " + textOf(rescale)});
    if (pass) {
        const char* by = pass->mode == UpscaleMode::Latent ? "latent" : pass->mode == UpscaleMode::Pixel ? "pixel" : "upscaler";
        out.push_back({"pass", "Sharpened \xc3\x97" + textOf(pass->scale) + " (" + by + "), strength "
                                   + textOf(pass->strength)});
    }
    if (regionBase > 0.0f) out.push_back({"regions", "Prompt alone " + textOf(regionBase) + " over the regions"});
    return out;
}

bool Given::drop(std::string_view id) {
    const Given before = *this;
    if (id == "size") size.reset();
    else if (id == "sampler") sampling.reset();
    else if (id == "negative") negativeGuidance = 0.0f;
    else if (id == "rescale") rescale = 0.0f;
    else if (id == "pass") pass.reset();
    else if (id == "regions") regionBase = 0.0f;
    return !(*this == before);
}

Opened openedOf(const gallery::GenerationRecord& record, const gallery::ReusePlan& plan, const models::Entry& model,
                const std::string& promptNow, const std::vector<upscale::UpscalerInfo>& upscalers, long long cardMb) {
    Opened           out;
    GenerationParams asked;
    sd::applyRecordedSettings(record, asked, {plan.keepSampler, plan.keepSize});

    out.steps    = std::clamp(asked.numSteps, 1, jobbuilder::kMaxSteps);
    out.guidance = std::clamp(asked.guidanceScale, 0.0f, jobbuilder::kMaxCfg);
    if (asked.seed >= 0) out.seed = asked.seed;
    if (const Sampling sampling{asked.sampler, asked.schedule}; sampling != Sampling{}) out.given.sampling = sampling;
    // The same as the guidance is none of its own.
    if (record.negativeCfg != record.cfg) out.given.negativeGuidance = std::clamp(record.negativeCfg, 0.0f, jobbuilder::kMaxCfg);
    out.given.rescale = std::clamp(record.cfgRescale, 0.0f, 1.0f);
    if (!plan.regions.empty()) out.given.regionBase = record.regionBase;

    if (!plan.keepSize) {
        // The image's model may not be installed: its size on the one selected.
        const imagesize::Size size = imagesize::fitFamily({record.width, record.height}, model.type);
        (imagesize::namedIndex(size, model.type) >= 0 ? out.size : out.given.size) = size;
        if (!model.capabilities.hiresCapable && size != imagesize::native(model.type))
            out.notes.push_back("Size of the image: " + std::to_string(record.width) + " \xc3\x97 "
                                + std::to_string(record.height) + " (the selected model has one size)");
    }

    // The pass made during the run. One given to the finished image is not of
    // the run (planReuse says it).
    if (record.hires.enabled && record.hires.source.empty()) {
        HiresConfig pass = asked.hires;
        bool        can  = model.capabilities.hiresCapable;
        if (!can) out.notes.push_back("Sharpened during the run: the selected model cannot");
        if (can && pass.mode == UpscaleMode::Upscaler) {
            const auto found = std::find_if(upscalers.begin(), upscalers.end(), [&](const upscale::UpscalerInfo& u) {
                return u.id == record.hires.upscaler;
            });
            can = found != upscalers.end();
            if (can) pass.upscaler = *found;
            else
                out.notes.push_back("Upscaler not installed: "
                                    + (record.hires.upscalerName.empty() ? record.hires.upscaler
                                                                         : record.hires.upscalerName)
                                    + ", the image is not sharpened during the run");
        }
        const imagesize::Size size = out.size ? *out.size : out.given.size.value_or(imagesize::native(model.type));
        if (can && samePass(pass, sharpen::duringRun(size, model.type, cardMb))) out.sharpens = true;
        else if (can) out.given.pass = pass;
    }

    // Other quality words of the model than then, or an image without the
    // prompt as it was typed.
    if (!record.otherTool.enabled && record.modelId == model.id && !record.compiledPrompt.empty()
        && promptNow != record.compiledPrompt)
        out.notes.push_back("The model is given other words for this prompt than it was then: the image will differ");
    return out;
}

}  // namespace create
