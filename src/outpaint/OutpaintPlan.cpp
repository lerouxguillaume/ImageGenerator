#include "OutpaintPlan.hpp"
#include "../inpaint/InpaintMask.hpp"
#include <algorithm>

namespace outpaint {

namespace {

int roundSide(int asked) {
    if (asked <= 0) return 0;
    const int step = imagesize::kStep;
    return std::max(((std::min(asked, kMaxExtend) + step / 2) / step) * step, step);
}

// One step off the larger of the two; false when both are at 0.
bool shrinkLarger(int& a, int& b) {
    int& larger = a >= b ? a : b;
    if (larger <= 0) return false;
    larger -= imagesize::kStep;
    return true;
}

} // namespace

Plan plan(int sourceW, int sourceH, Sides asked, ModelType type) {
    const imagesize::Limits lim = imagesize::limits(type);
    Plan p;
    p.base  = imagesize::forSource(sourceW, sourceH, type);
    p.added = {roundSide(asked.left), roundSide(asked.top), roundSide(asked.right), roundSide(asked.bottom)};
    Sides& a = p.added;

    while (p.base.w + a.left + a.right > lim.maxSide && shrinkLarger(a.left, a.right)) {}
    while (p.base.h + a.top + a.bottom > lim.maxSide && shrinkLarger(a.top, a.bottom)) {}
    // Too many pixels: a step off the side that adds the most, until it fits.
    for (;;) {
        const long long w = p.base.w + a.left + a.right;
        const long long h = p.base.h + a.top + a.bottom;
        if (w * h <= lim.maxPixels) break;
        const int widest  = std::max(a.left, a.right);
        const int tallest = std::max(a.top, a.bottom);
        const bool done = widest >= tallest ? !shrinkLarger(a.left, a.right)
                                            : !shrinkLarger(a.top, a.bottom);
        if (done) break;
    }

    p.canvas = {p.base.w + a.left + a.right, p.base.h + a.top + a.bottom};
    p.x = a.left;
    p.y = a.top;
    return p;
}

int featherRadius(int w, int h) {
    return std::min(6 * inpaint::featherRadius(w, h), inpaint::kMaxFeather);
}

std::string describe(const Sides& sides) {
    std::string out;
    const auto add = [&out](int px, const char* where) {
        if (px <= 0) return;
        if (!out.empty()) out += ", ";
        out += std::to_string(px) + " px " + where;
    };
    add(sides.left, "on the left");
    add(sides.top, "at the top");
    add(sides.right, "on the right");
    add(sides.bottom, "at the bottom");
    return out;
}

} // namespace outpaint
