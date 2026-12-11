#pragma once
#include "GenerationParams.hpp"
#include "../../sampling/SdSampler.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../inpaint/InpaintMask.hpp"

#include <algorithm>
#include <optional>
#include <string_view>

namespace sd {

// The hires mode as the generation data names it (SdHires' hiresModeName) and
// as --hires-mode takes it; nothing for another word.
inline std::optional<UpscaleMode> hiresModeFromId(std::string_view id) {
    if (id == "pixel")    return UpscaleMode::Pixel;
    if (id == "latent")   return UpscaleMode::Latent;
    if (id == "upscaler") return UpscaleMode::Upscaler;
    return std::nullopt;
}

// What the panel keeps of its own over a record (gallery::ReusePlan says when).
struct KeepOwn {
    bool sampler = false;   // another tool's sampler the app does not have
    bool size    = false;   // a record without a size (another tool's text without "Size")
};

// The plain settings of a record: the ones Reuse in the window and every
// other user of a record take as they are. Hires off keeps the hires values,
// for the next time it is turned on (in the window, the sliders as they were).
inline void applyRecordedSettings(const gallery::GenerationRecord& r, GenerationParams& p, KeepOwn keep = {}) {
    p.seed                  = r.seed;
    p.numSteps              = std::max(r.steps, 1);
    if (!keep.sampler) {
        p.sampler  = sd::samplerFromId(r.sampler).value_or(Sampler::DpmPp2M);
        p.schedule = sd::scheduleFromId(r.schedule).value_or(NoiseSchedule::Karras);
    }
    p.guidanceScale         = r.cfg;
    p.negativeGuidanceScale = r.negativeCfg;
    p.cfgRescale            = r.cfgRescale;
    if (!keep.size) {
        p.width  = r.width;
        p.height = r.height;
    }
    p.hires.enabled = r.hires.enabled;
    if (r.hires.enabled) {
        // An "upscaler" without an upscaler installed is run as Pixel
        // (SettingsPanel::effectiveHiresMode, the headless resolution).
        p.hires.mode     = hiresModeFromId(r.hires.mode).value_or(UpscaleMode::Pixel);
        p.hires.scale    = r.hires.scale;
        p.hires.strength = r.hires.strength;
        p.hires.steps    = r.hires.steps;
    }
}

// The settings of a run, from the generation data of an image: what the Reuse
// button of the window puts back, as far as it is in the record itself. The
// files (model, LoRAs, source image, ControlNet and its image) are recorded by
// name only: the caller finds them (the window's Detail, the headless --from-image, whose
// flags are applied after this and win). The plain settings are
// applyRecordedSettings', the ones Reuse takes; the rest (img2img, regions,
// ControlNet) the window's Reuse puts on its cards from gallery::planReuse.
inline void applyRecord(const gallery::GenerationRecord& r, GenerationParams& p) {
    applyRecordedSettings(r, p);
    if (r.img2img.enabled) p.strength = r.img2img.strength;
    if (r.img2img.enabled && r.img2img.inpaint) {
        // A fill this build does not know: the source as it is.
        p.maskFill = inpaint::maskFillFromId(r.img2img.fill).value_or(MaskFill::Original);
        if (p.maskFill == MaskFill::Colour)
            p.maskFillColour = inpaint::colourFromHex(r.img2img.fillColour).value_or(inpaint::kDefaultFillColour);
    }
    if (r.img2img.enabled && r.img2img.inpaint) p.maskFeather = r.img2img.feather;
    if (r.img2img.enabled && r.img2img.extend.any()) {
        // The size recorded is that of the extended image: the source and what
        // is added decide it again, it is not asked for.
        p.extend = r.img2img.extend;
        p.width = p.height = 0;
    }
    // A prompt per region: the regions as they were run.
    p.regions    = r.regions;
    p.regionBase = r.regions.empty() ? 0.0f : r.regionBase;
    if (r.control.enabled) {
        p.control.strength = r.control.strength;
        p.control.image    = controlnet::withDefaults(r.control.image);
    }
}

} // namespace sd
