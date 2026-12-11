#include "EditSession.hpp"

#include <system_error>

namespace edit {

void Session::reset() {
    mask_.reset(0, 0);
    brushOn_ = false;
    extend_  = {};
}

float Session::begin(const std::string& path, imagesize::Size size, float strength) {
    if (path.empty()) return strength;
    if (path != source_) {
        source_ = path;
        reset();
    }
    sourceSize_ = size;
    return startStrength(strength);
}

void Session::leave() {
    source_.clear();
    sourceSize_ = {};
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

float Session::toggleBrush(float strength) {
    brushOn_ = !brushOn_;
    return brushOn_ && !painted() && strength < kBrushStartStrength ? kBrushStartStrength : strength;
}

bool Session::shown(const std::string& path, int imageW, int imageH) {
    if (!active() || path != source_) return false;
    if (!mask_.hasCanvas()) {
        const auto [w, h] = inpaint::MaskCanvas::sizeFor(imageW, imageH);
        mask_.reset(w, h);
    }
    return true;
}

float Session::toggleExtend(int side, int amount, float strength) {
    int* const sides[4] = {&extend_.left, &extend_.top, &extend_.right, &extend_.bottom};
    if (side < 0 || side > 3) return strength;
    const bool first = !extend_.any();
    *sides[side] = *sides[side] > 0 ? 0 : amount;
    return first && extend_.any() && strength < outpaint::kStartStrength ? outpaint::kStartStrength : strength;
}

void Session::setExtendAmount(int amount) {
    for (int* side : {&extend_.left, &extend_.top, &extend_.right, &extend_.bottom})
        if (*side > 0) *side = amount;
}

} // namespace edit
