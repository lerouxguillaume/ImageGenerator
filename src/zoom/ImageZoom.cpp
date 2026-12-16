#include "ImageZoom.hpp"

#include <algorithm>
#include <cmath>

namespace zoom {
namespace {

constexpr double kNotch = 1.25;

// The place at the middle of the pane, kept where no empty band shows: a
// picture that is not larger than the pane is in its middle.
double held(double place, double shown, double pane) {
    if (shown <= pane) return 0.5;
    const double half = pane / shown / 2.0;
    return std::clamp(place, half, 1.0 - half);
}

}  // namespace

Size fitted(Size picture, Size pane) {
    if (picture.w <= 0.0 || picture.h <= 0.0 || pane.w <= 0.0 || pane.h <= 0.0) return {};
    const double scale = std::min(pane.w / picture.w, pane.h / picture.h);
    return {picture.w * scale, picture.h * scale};
}

double fullFactor(Size picture, Size pane, double density) {
    const Size fit = fitted(picture, pane);
    return fit.w > 0.0 && density > 0.0 ? picture.w / (fit.w * density) : 1.0;
}

void Zoom::to(double factor, double px, double py, Size picture, Size pane) {
    const Size fit = fitted(picture, pane);
    if (fit.w <= 0.0) return;
    factor = std::clamp(factor, 1.0, kMost);
    // The place under the mouse, before and after.
    const Rect   now = of(picture, pane);
    const double ux  = std::clamp((px - now.x) / now.w, 0.0, 1.0);
    const double uy  = std::clamp((py - now.y) / now.h, 0.0, 1.0);
    factor_          = factor;
    const Size shown{fit.w * factor, fit.h * factor};
    x_ = held(ux + (pane.w / 2.0 - px) / shown.w, shown.w, pane.w);
    y_ = held(uy + (pane.h / 2.0 - py) / shown.h, shown.h, pane.h);
}

void Zoom::wheel(double steps, double px, double py, Size picture, Size pane) {
    to(factor_ * std::pow(kNotch, steps), px, py, picture, pane);
}

void Zoom::drag(double dx, double dy, Size picture, Size pane) {
    const Size fit = fitted(picture, pane);
    if (fit.w <= 0.0) return;
    const Size shown{fit.w * factor_, fit.h * factor_};
    x_ = held(x_ - dx / shown.w, shown.w, pane.w);
    y_ = held(y_ - dy / shown.h, shown.h, pane.h);
}

void Zoom::toggle(double px, double py, Size picture, Size pane, double full) {
    if (!whole()) reset();
    else to(full > 1.2 ? full : 2.0, px, py, picture, pane);
}

Rect Zoom::of(Size picture, Size pane) const {
    const Size fit = fitted(picture, pane);
    const Size shown{fit.w * factor_, fit.h * factor_};
    if (shown.w <= 0.0) return {};
    return {pane.w / 2.0 - held(x_, shown.w, pane.w) * shown.w, pane.h / 2.0 - held(y_, shown.h, pane.h) * shown.h,
            shown.w, shown.h};
}

}  // namespace zoom
