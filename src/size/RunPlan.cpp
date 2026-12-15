#include "RunPlan.hpp"
#include "../family/ModelFamily.hpp"

#include <algorithm>

namespace imagesize {

std::optional<Size> askedOf(Size panel, bool edit, const Capable& c) {
    if (edit || !c.hires) return std::nullopt;
    return panel;
}

RunSize runSize(const SizeInput& in) {
    RunSize r;
    const bool sourceKnown = in.edit && in.source.w > 0 && in.source.h > 0;
    const bool asked       = in.asked.w > 0 || in.asked.h > 0;
    r.wanted = in.own;
    if (sourceKnown && in.extend.any() && in.capable.vaeEncoder && canExtend(in.capable)) {
        r.wanted = outpaint::plan(in.source.w, in.source.h, in.extend, in.family).canvas;
        r.from   = RunSize::From::Extended;
    } else if (asked) {
        r.wanted = effective(in.asked, in.family);
        r.from   = RunSize::From::Asked;
    } else if (sourceKnown) {
        r.wanted = forSource(in.source.w, in.source.h, in.family);
        r.from   = RunSize::From::Source;
    }
    // A UNet of one size runs nothing else; nor, for an Edit, a VAE encoder of
    // one size (without any encoder the Edit is refused before this matters).
    const bool canRun = in.capable.hires
                     && (!in.edit || !in.capable.vaeEncoder || in.capable.pixelHires);
    r.size = r.wanted;
    if (r.wanted != in.own && !canRun) {
        r.size         = in.own;
        r.fixedByModel = true;
    }
    return r;
}

HiresRun hiresRun(const HiresInput& in) {
    HiresRun r;
    if (in.enabled) {
        if (!in.capable.hires) r.off = HiresRun::Off::NotCapable;
        else if (in.inpaint)   r.off = HiresRun::Off::Inpaint;
        else if (in.edit)      r.off = HiresRun::Off::Edit;
        r.on = r.off == HiresRun::Off::No;
    }

    r.mode = in.mode;
    if (r.mode != UpscaleMode::Latent && !in.capable.pixelHires) r.mode = UpscaleMode::Latent;
    if (r.mode == UpscaleMode::Upscaler && !in.upscalerInstalled) r.mode = UpscaleMode::Pixel;

    const ModelFamily& family = modelfamily::of(in.family);
    const bool ceiled = family.hiresScaleCeiling > 0.0f;
    r.scaleCeiled  = ceiled ? std::min(in.scale, family.hiresScaleCeiling) : in.scale;
    // Lowered only (hiresScaleAllowed raises a scale under 1 to 1; the pass
    // size does that itself, the scale recorded stays as asked).
    r.scale        = std::min(r.scaleCeiled, hiresScaleAllowed(in.base, r.scaleCeiled, in.family));
    r.pass         = hiresPassSize(in.base, r.scale, in.family);
    // Whole steps of the slider only: 1.22 allowed gives 1.20.
    r.sliderMax    = ceiled ? hiresSliderMax(hiresScaleAllowed(in.base, family.hiresScaleCeiling, in.family))
                            : family.hiresSliderEnd;
    return r;
}

std::optional<SharpenPass> sharpenPass(Size base, ModelType family, long long cardMb) {
    if (base.w <= 0 || base.h <= 0) return std::nullopt;
    std::optional<SharpenPass> best;
    double                     bestCut = 1.0;
    // From the largest down, in steps finer than the sizes that come of them.
    constexpr int kParts = 200;
    for (int at = static_cast<int>(kSharpenScale * kParts); at > kParts; --at) {
        const float scale = static_cast<float>(at) / kParts;
        const Size  size  = hiresPassSize(base, scale, family);
        if ((best && best->size == size) || hiresPassSlow(size, family, cardMb)) continue;
        const Cover  cover = coverOf(base, size);
        const double cut   = 1.0 - static_cast<double>(size.pixels()) / static_cast<double>(cover.scaled.pixels());
        if (cut < bestCut) {
            best    = SharpenPass{scale, size};
            bestCut = cut;
        }
        if (cut <= kSharpenCut) break;
    }
    return best;
}

} // namespace imagesize
