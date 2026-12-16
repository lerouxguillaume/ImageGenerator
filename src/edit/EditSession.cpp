#include "EditSession.hpp"

#include <algorithm>
#include <cmath>
#include <system_error>

namespace edit {

void Session::reset() {
    mask_.reset(0, 0);
    brushSize_    = kBrushStartSize;
    erases_       = false;
    fill_         = MaskFill::Original;
    fillColour_   = inpaint::kDefaultFillColour;
    softEdge_     = kAutoEdge;
    recolour_     = kRecolourStart;
    extend_       = {};
    extendAmount_ = kExtendStart;
}

void Session::begin(const std::string& path, imagesize::Size size) {
    if (path.empty()) return;
    if (path != source_) {
        source_   = path;
        strength_ = startStrength(strength_);
        reset();
    }
    sourceSize_ = size;
}

void Session::goOn(const std::string& path, imagesize::Size size) {
    if (path.empty() || path == source_) return;
    source_     = path;
    sourceSize_ = size;
    strength_   = startStrength(strength_);
    extend_     = {};
    const auto [w, h] = inpaint::MaskCanvas::sizeFor(size.w, size.h);
    mask_.reset(w, h);
}

void Session::setStrength(double strength) {
    if (!std::isfinite(strength)) return;
    strength_ = static_cast<float>(std::clamp(strength, kStrengthRange.min, kStrengthRange.max));
}

void Session::leave() {
    source_.clear();
    sourceSize_ = {};
    strength_   = kStartStrength;
    reset();
}

bool Session::imageDeleted(const std::filesystem::path& deleted) {
    if (!active()) return false;
    std::error_code ec;
    if (std::filesystem::weakly_canonical(source_, ec) != std::filesystem::weakly_canonical(deleted, ec)
        && std::filesystem::exists(source_, ec))
        return false;
    leave();
    return true;
}

bool Session::modelCannotEdit() {
    if (!active()) return false;
    leave();
    return true;
}

void Session::startPainting() {
    if (!active()) return;
    if (!mask_.hasCanvas()) {
        const auto [w, h] = inpaint::MaskCanvas::sizeFor(sourceSize_.w, sourceSize_.h);
        mask_.reset(w, h);
    }
    if (!painted()) strength_ = std::max(strength_, kBrushStartStrength);
}

void Session::setBrushSize(double size) {
    if (std::isfinite(size)) brushSize_ = std::clamp(size, kBrushRange.min, kBrushRange.max);
}

float Session::brushRadius() const {
    return std::max(1.0f, static_cast<float>(brushSize_ / 200.0 * std::min(mask_.width(), mask_.height())));
}

void Session::setSoftEdge(int pixels) { softEdge_ = pixels < 0 ? kAutoEdge : std::min(pixels, inpaint::kMaxFeather); }

bool Session::noiseStays() const {
    return fill_ == MaskFill::Noise && strength_ < inpaint::kNoiseFillMinStrength;
}

void Session::toggleExtend(int side) {
    int* const sides[4] = {&extend_.left, &extend_.top, &extend_.right, &extend_.bottom};
    if (side < 0 || side > 3) return;
    const bool first = !extend_.any();
    *sides[side] = *sides[side] > 0 ? 0 : extendAmount_;
    if (first && extend_.any()) strength_ = std::max(strength_, outpaint::kStartStrength);
}

void Session::setExtendAmount(double amount) {
    if (!std::isfinite(amount)) return;
    const double steps = std::round(std::clamp(amount, kExtendRange.min, kExtendRange.max) / kExtendRange.step);
    extendAmount_ = static_cast<int>(steps * kExtendRange.step);
    for (int* side : {&extend_.left, &extend_.top, &extend_.right, &extend_.bottom})
        if (*side > 0) *side = extendAmount_;
}

} // namespace edit
