#include "ImageSize.hpp"
#include <algorithm>
#include <cmath>

namespace imagesize {

namespace {

int roundToStep(int v)  { return ((v + kStep / 2) / kStep) * kStep; }
int floorToStep(int v)  { return (v / kStep) * kStep; }

ModelType otherFamily(ModelType type) {
    return type == ModelType::SDXL ? ModelType::SD15 : ModelType::SDXL;
}

} // namespace

Limits limits(ModelType type) {
    const ModelFamily& family = modelfamily::of(type);
    return {family.nativeSide, family.minSide, family.maxSide, family.maxPixels};
}

Size native(ModelType type) {
    const int side = limits(type).native;
    return {side, side};
}

Size snap(Size asked, ModelType type) {
    const Limits lim = limits(type);
    Size s{std::clamp(roundToStep(asked.w), lim.minSide, lim.maxSide),
           std::clamp(roundToStep(asked.h), lim.minSide, lim.maxSide)};
    // Too many pixels: both sides go down together. Rounding down can leave
    // the longer side one step too long on a very narrow image, hence the loop.
    while (s.pixels() > lim.maxPixels) {
        const double k = std::sqrt(static_cast<double>(lim.maxPixels) / static_cast<double>(s.pixels()));
        Size next{std::max(floorToStep(static_cast<int>(s.w * k)), lim.minSide),
                  std::max(floorToStep(static_cast<int>(s.h * k)), lim.minSide)};
        if (next == s) {
            // Both at a floor of the rounding: take one step off the longer side.
            (s.w >= s.h ? next.w : next.h) -= kStep;
        }
        s = next;
    }
    return s;
}

Size effective(Size asked, ModelType type) {
    const Size own = native(type);
    return snap({asked.w > 0 ? asked.w : own.w, asked.h > 0 ? asked.h : own.h}, type);
}

const std::array<NamedSize, kNamedCount>& named(ModelType type) {
    const auto listOf = [](const ModelFamily& family) {
        std::array<NamedSize, kNamedCount> list{};
        for (std::size_t i = 0; i < list.size(); ++i)
            list[i] = {family.namedSizes[i].name, {family.namedSizes[i].w, family.namedSizes[i].h}};
        return list;
    };
    static const std::array<NamedSize, kNamedCount> sd15 = listOf(modelfamily::kSd15);
    static const std::array<NamedSize, kNamedCount> sdxl = listOf(modelfamily::kSdxl);
    return type == ModelType::SDXL ? sdxl : sd15;
}

int namedIndex(Size size, ModelType type) {
    const Size s = effective(size, type);
    const auto& list = named(type);
    for (int i = 0; i < kNamedCount; ++i)
        if (list[static_cast<size_t>(i)].size == s) return i;
    return -1;
}

Size fitFamily(Size size, ModelType type, std::optional<ModelType> from) {
    if (size.w <= 0 || size.h <= 0) return size;
    if (from && *from == type) return size;
    if (namedIndex(size, type) >= 0) return size;
    const auto& theirs = named(otherFamily(type));
    for (int i = 0; i < kNamedCount; ++i)
        if (theirs[static_cast<size_t>(i)].size == size) return named(type)[static_cast<size_t>(i)].size;
    const Limits lim = limits(type);
    if (from) {
        // The same image at this family's scale.
        const double k = static_cast<double>(lim.native) / limits(*from).native;
        return forSource(static_cast<int>(std::lround(size.w * k)), static_cast<int>(std::lround(size.h * k)), type);
    }
    const bool runs = size.w >= lim.minSide && size.h >= lim.minSide && size.w <= lim.maxSide
                   && size.h <= lim.maxSide && size.pixels() <= lim.maxPixels;
    return runs ? size : forSource(size.w, size.h, type);
}

Size forSource(int sourceW, int sourceH, ModelType type) {
    if (sourceW <= 0 || sourceH <= 0) return native(type);
    const Limits lim = limits(type);
    // Brought inside the limits before the rounding, so that the ratio is that
    // of the source and not that of a size already cut at a side.
    double w = sourceW, h = sourceH;
    const double shrink = std::min({1.0,
                                    std::sqrt(static_cast<double>(lim.maxPixels) / (w * h)),
                                    lim.maxSide / w, lim.maxSide / h});
    w *= shrink; h *= shrink;
    const double grow = std::max({1.0, lim.minSide / w, lim.minSide / h});
    w *= grow; h *= grow;
    return snap({static_cast<int>(std::lround(w)), static_cast<int>(std::lround(h))}, type);
}

float hiresScaleAllowed(Size base, float scale, ModelType type) {
    const long long maxPixels = modelfamily::of(type).hiresMaxPixels;
    if (maxPixels <= 0 || base.pixels() <= 0) return std::max(scale, 1.0f);
    const float ceiling = static_cast<float>(
        std::sqrt(static_cast<double>(maxPixels) / static_cast<double>(base.pixels())));
    return std::max(std::min(scale, ceiling), 1.0f);
}

float hiresSliderMax(float allowed) {
    const float steps = std::floor((allowed - 1.0f) / kHiresScaleStep + 1e-3f);
    return 1.0f + std::max(steps, 1.0f) * kHiresScaleStep;
}

float hiresSliderScale(float position, float sliderMax) {
    const float t   = std::min(std::max(position, 0.0f), 1.0f);
    const float raw = 1.0f + t * (sliderMax - 1.0f);
    if (raw >= sliderMax - 1e-4f) return sliderMax;
    return 1.0f + std::round((raw - 1.0f) / kHiresScaleStep) * kHiresScaleStep;
}

namespace {
// The nearest multiple of kStep, strictly above the base's side. kStep for
// both families: it gives a latent that can be halved three times, which
// SD 1.5 needs (SDXL needs two), and every hires size validated on SDXL
// (1280, 1536) is such a multiple.
int hiresSide(int side, float scale) {
    const int target  = static_cast<int>(std::lround(static_cast<float>(side) * scale));
    int       snapped = ((target + kStep / 2) / kStep) * kStep;
    if (snapped <= side) snapped = (side / kStep + 1) * kStep;
    return snapped;
}
// A 12 GB card reads a little under or at 12288 MiB.
constexpr long long kSlowHiresCardMb = 12LL * 1024 + 256;
} // namespace

Size hiresPassSize(Size base, float scale, ModelType type) {
    const float allowed = hiresScaleAllowed(base, scale, type);
    return {hiresSide(base.w, allowed), hiresSide(base.h, allowed)};
}

Cover coverOf(Size from, Size to) {
    if (from.w <= 0 || from.h <= 0) return {to, 0, 0};
    const long long fw = from.w, fh = from.h, tw = to.w, th = to.h;
    Cover cover{to, 0, 0};
    // Whole numbers throughout: the same shape gives `to` exactly.
    if (tw * fh >= th * fw)   // the width asks for the larger factor
        cover.scaled.h = static_cast<int>((fh * tw + fw - 1) / fw);
    else
        cover.scaled.w = static_cast<int>((fw * th + fh - 1) / fh);
    cover.left = (cover.scaled.w - to.w) / 2;
    cover.top  = (cover.scaled.h - to.h) / 2;
    return cover;
}

bool hiresPassSlow(Size pass, ModelType type, long long cardMb) {
    if (cardMb <= 0 || cardMb > kSlowHiresCardMb) return false;
    return pass.pixels() > modelfamily::of(type).hiresSlowPixels;
}

} // namespace imagesize
