#include "MaskCanvas.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace inpaint {

std::pair<int, int> MaskCanvas::sizeFor(int imageW, int imageH, int maxSide) {
    if (imageW <= 0 || imageH <= 0) return {0, 0};
    const int longer = std::max(imageW, imageH);
    if (longer <= maxSide) return {imageW, imageH};
    const double k = static_cast<double>(maxSide) / longer;
    return {std::max(1, static_cast<int>(std::lround(imageW * k))),
            std::max(1, static_cast<int>(std::lround(imageH * k)))};
}

void MaskCanvas::reset(int w, int h) {
    w_ = std::max(0, w);
    h_ = std::max(0, h);
    grey_.assign(static_cast<std::size_t>(w_) * static_cast<std::size_t>(h_), 0);
    painted_ = 0;
    past_.clear();
    begun_ = false;
    ++revision_;
}

void MaskCanvas::keep(Past past) {
    if (past_.size() == kUndoMost) past_.pop_front();
    past_.push_back(std::move(past));
}

bool MaskCanvas::undo() {
    if (past_.empty()) return false;
    grey_    = std::move(past_.back().grey);
    painted_ = past_.back().painted;
    past_.pop_back();
    ++revision_;
    return true;
}

void MaskCanvas::clear() {
    if (painted_ == 0) return;
    keep({grey_, painted_});
    std::fill(grey_.begin(), grey_.end(), std::uint8_t{0});
    painted_ = 0;
    ++revision_;
}

void MaskCanvas::stroke(float x0, float y0, float x1, float y1, float radius, bool paint, int endX) {
    if (!hasCanvas() || radius <= 0.0f) return;
    const int left   = std::max(0, static_cast<int>(std::floor(std::min(x0, x1) - radius)));
    const int right  = std::min(std::min(w_, endX) - 1,
                                static_cast<int>(std::ceil(std::max(x0, x1) + radius)));
    const int top    = std::max(0, static_cast<int>(std::floor(std::min(y0, y1) - radius)));
    const int bottom = std::min(h_ - 1, static_cast<int>(std::ceil(std::max(y0, y1) + radius)));
    const float dx = x1 - x0, dy = y1 - y0;
    const float len2 = dx * dx + dy * dy;
    const float r2 = radius * radius;
    const std::uint8_t value = paint ? 255 : 0;
    bool changed = false;
    Past before;
    if (begun_) before = {grey_, painted_};
    for (int y = top; y <= bottom; ++y)
        for (int x = left; x <= right; ++x) {
            // Distance from the centre of the pixel to the segment.
            const float px = static_cast<float>(x) + 0.5f - x0, py = static_cast<float>(y) + 0.5f - y0;
            const float t  = len2 > 0.0f ? std::clamp((px * dx + py * dy) / len2, 0.0f, 1.0f) : 0.0f;
            const float ex = px - t * dx, ey = py - t * dy;
            if (ex * ex + ey * ey > r2) continue;
            std::uint8_t& cell = grey_[static_cast<std::size_t>(y) * static_cast<std::size_t>(w_) + static_cast<std::size_t>(x)];
            if (cell == value) continue;
            cell = value;
            if (paint) ++painted_; else --painted_;
            changed = true;
        }
    if (!changed) return;
    ++revision_;
    if (begun_) keep(std::move(before));
    begun_ = false;
}

} // namespace inpaint
