#include "EditSession.hpp"

#include <algorithm>
#include <cmath>
#include <system_error>

namespace edit {

void Session::reset() {
    mask_.reset(0, 0);
    brushOn_ = false;
    extend_  = {};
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

void Session::toggleBrush() {
    brushOn_ = !brushOn_;
    if (brushOn_ && !painted()) strength_ = std::max(strength_, kBrushStartStrength);
}

bool Session::shown(const std::string& path, int imageW, int imageH) {
    if (!active() || path != source_) return false;
    if (!mask_.hasCanvas()) {
        const auto [w, h] = inpaint::MaskCanvas::sizeFor(imageW, imageH);
        mask_.reset(w, h);
    }
    return true;
}

void Session::toggleExtend(int side, int amount) {
    int* const sides[4] = {&extend_.left, &extend_.top, &extend_.right, &extend_.bottom};
    if (side < 0 || side > 3) return;
    const bool first = !extend_.any();
    *sides[side] = *sides[side] > 0 ? 0 : amount;
    if (first && extend_.any()) strength_ = std::max(strength_, outpaint::kStartStrength);
}

void Session::setExtendAmount(int amount) {
    for (int* side : {&extend_.left, &extend_.top, &extend_.right, &extend_.bottom})
        if (*side > 0) *side = amount;
}

} // namespace edit
