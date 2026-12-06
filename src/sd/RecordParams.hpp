#pragma once
#include "GenerationParams.hpp"
#include "SdSampler.hpp"
#include "../gallery/ImageMetadata.hpp"

#include <algorithm>

namespace sd {

// The settings of a run, from the generation data of an image: what the Reuse
// button of the window puts back, as far as it is in the record itself. The
// files (model, LoRAs, source image, ControlNet and its image) are recorded by
// name only: the caller finds them (the window's Detail, the headless --from-image, whose
// flags are applied after this and win).
inline void applyRecord(const gallery::GenerationRecord& r, GenerationParams& p) {
    p.seed                  = r.seed;
    p.numSteps              = std::max(r.steps, 1);
    p.sampler               = sd::samplerFromId(r.sampler).value_or(Sampler::DpmPp2M);
    p.schedule              = sd::scheduleFromId(r.schedule).value_or(NoiseSchedule::Karras);
    p.guidanceScale         = r.cfg;
    p.negativeGuidanceScale = r.negativeCfg;
    p.cfgRescale            = r.cfgRescale;
    p.width                 = r.width;
    p.height                = r.height;
    p.hires.enabled         = r.hires.enabled;
    if (r.hires.enabled) {
        p.hires.mode     = r.hires.mode == "latent"   ? UpscaleMode::Latent
                         : r.hires.mode == "upscaler" ? UpscaleMode::Upscaler
                                                      : UpscaleMode::Pixel;
        p.hires.scale    = r.hires.scale;
        p.hires.strength = r.hires.strength;
        p.hires.steps    = r.hires.steps;
    }
    if (r.img2img.enabled) p.strength = r.img2img.strength;
    if (r.img2img.enabled && r.img2img.inpaint && r.img2img.fill == "surroundings")
        p.maskFill = MaskFill::Surroundings;
    if (r.img2img.enabled && r.img2img.inpaint) p.maskFeather = r.img2img.feather;
    if (r.control.enabled) {
        p.control.strength = r.control.strength;
        p.control.image    = controlnet::withDefaults(r.control.image);
    }
}

} // namespace sd
