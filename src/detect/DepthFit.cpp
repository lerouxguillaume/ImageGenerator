#include "DepthFit.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace detect {

InputSize depthInputSize(int imageW, int imageH, int side, int multiple, int maxSide) {
    if (imageW < 1 || imageH < 1 || side < 1 || multiple < 1 || maxSide < side)
        throw std::invalid_argument("depthInputSize: a size or a multiple under 1, or maxSide under side");
    const double shortSide = std::min(imageW, imageH), longSide = std::max(imageW, imageH);
    double scale = side / shortSide;
    if (longSide * scale > maxSide) scale = maxSide / longSide;
    const auto fit = [&](int pixels) {
        const int rounded = static_cast<int>(std::lround(pixels * scale / multiple)) * multiple;
        // Rounding can pass maxSide by a part of `multiple`: take the multiple under it.
        return std::max(multiple, std::min(rounded, maxSide / multiple * multiple));
    };
    return {fit(imageW), fit(imageH)};
}

void normalizeNearness(std::vector<float>& values) {
    float low = std::numeric_limits<float>::infinity(), high = -std::numeric_limits<float>::infinity();
    for (const float v : values)
        if (std::isfinite(v)) { low = std::min(low, v); high = std::max(high, v); }
    const float range = high - low;
    for (float& v : values)
        v = std::isfinite(v) && range > 0.0f ? (v - low) / range : 0.0f;
}

} // namespace detect
