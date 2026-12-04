#include "InpaintMask.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace inpaint {

namespace {

// One pass of a filter along the rows, then along the columns. `op` reduces the
// values of a window of 2 * radius + 1 cells (cut at the borders) to one.
template <class Op>
std::vector<float> separable(const std::vector<float>& in, int w, int h, int radius, Op op) {
    std::vector<float> tmp(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int a = std::max(0, x - radius), b = std::min(w - 1, x + radius);
            tmp[static_cast<std::size_t>(y) * w + x] =
                op(&in[static_cast<std::size_t>(y) * w + a], 1, b - a + 1);
        }
    for (int y = 0; y < h; ++y) {
        const int a = std::max(0, y - radius), b = std::min(h - 1, y + radius);
        for (int x = 0; x < w; ++x)
            out[static_cast<std::size_t>(y) * w + x] =
                op(&tmp[static_cast<std::size_t>(a) * w + x], w, b - a + 1);
    }
    return out;
}

float windowMax(const float* p, int stride, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) m = std::max(m, p[static_cast<std::ptrdiff_t>(i) * stride]);
    return m;
}

float windowMean(const float* p, int stride, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += p[static_cast<std::ptrdiff_t>(i) * stride];
    return s / static_cast<float>(n);
}

} // namespace

int featherRadius(int w, int h) {
    return std::max(4, static_cast<int>(std::lround(std::min(w, h) / 64.0)));
}

std::vector<float> fromGrey(const std::uint8_t* grey, int w, int h) {
    std::vector<float> mask(static_cast<std::size_t>(w) * h);
    for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = grey[i] > 127 ? 1.0f : 0.0f;
    return mask;
}

bool isEmpty(const std::vector<float>& mask) {
    return std::none_of(mask.begin(), mask.end(), [](float v) { return v > 0.0f; });
}

std::vector<float> feather(const std::vector<float>& mask, int w, int h, int radius) {
    if (radius <= 0 || mask.empty()) return mask;
    // Grown by half the radius, then averaged over the same half: the average
    // window of a painted pixel then lies entirely in the grown area (value 1),
    // and the fall to 0 happens outside what was painted, over `radius` pixels.
    const int half = std::max(1, (radius + 1) / 2);
    const int a    = std::max(1, half / 2);
    auto grown = separable(mask, w, h, half, windowMax);
    // Two short averages give a smoother ramp than one long one.
    auto soft = separable(grown, w, h, a, windowMean);
    soft      = separable(soft, w, h, half - a, windowMean);
    // Rounding in the sums must not leave the painted area a hair under 1, nor
    // the far outside a hair above 0.
    for (std::size_t i = 0; i < soft.size(); ++i) {
        if (mask[i] >= 1.0f || soft[i] > 0.999f) soft[i] = 1.0f;
        else if (soft[i] < 0.001f) soft[i] = 0.0f;
    }
    return soft;
}

std::vector<float> toLatent(const std::vector<float>& feathered, int w, int h) {
    const int lw = w / 8, lh = h / 8;
    std::vector<float> out(static_cast<std::size_t>(lw) * lh, 0.0f);
    for (int y = 0; y < lh * 8; ++y)
        for (int x = 0; x < lw * 8; ++x)
            if (feathered[static_cast<std::size_t>(y) * w + x] > 0.0f)
                out[static_cast<std::size_t>(y / 8) * lw + x / 8] = 1.0f;
    return out;
}

void keepOutside(std::vector<float>& x,
                 const std::vector<float>& source,
                 const std::vector<float>& noise,
                 float sigma,
                 const std::vector<float>& latentMask,
                 int channels) {
    const std::size_t plane = latentMask.size();
    for (int c = 0; c < channels; ++c)
        for (std::size_t i = 0; i < plane; ++i) {
            if (latentMask[i] > 0.0f) continue;
            const std::size_t j = static_cast<std::size_t>(c) * plane + i;
            x[j] = source[j] + noise[j] * sigma;
        }
}

void pasteBack(std::uint8_t* generated, const std::uint8_t* source,
               const std::vector<float>& feathered, int w, int h, int channels) {
    const std::size_t pixels = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < pixels; ++i) {
        const float m = feathered[i];
        if (m >= 1.0f) continue;
        for (int c = 0; c < channels; ++c) {
            const std::size_t j = i * static_cast<std::size_t>(channels) + c;
            generated[j] = m <= 0.0f
                ? source[j]
                : static_cast<std::uint8_t>(std::lround(m * static_cast<float>(generated[j])
                                                        + (1.0f - m) * static_cast<float>(source[j])));
        }
    }
}

} // namespace inpaint
