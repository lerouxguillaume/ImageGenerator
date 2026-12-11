#include "SimccDecode.hpp"

#include <algorithm>
#include <stdexcept>

namespace detect {

failure::Result<std::vector<PixelPoint>> decodeSimcc(const float* xScores, std::size_t xBins,
                                    const float* yScores, std::size_t yBins,
                                    std::size_t points, float split) {
    if (xScores == nullptr || yScores == nullptr || !(split > 0.0f))
        throw std::logic_error("SimCC: no scores, or a split that is not positive");
    if (xBins == 0 || yBins == 0) return failure::input("SimCC: the keypoint model gives no scores");
    std::vector<PixelPoint> result;
    result.reserve(points);
    for (std::size_t p = 0; p < points; ++p) {
        const float* xs = xScores + p * xBins;
        const float* ys = yScores + p * yBins;
        const float* bestX = std::max_element(xs, xs + xBins);
        const float* bestY = std::max_element(ys, ys + yBins);
        result.push_back({static_cast<float>(bestX - xs) / split,
                          static_cast<float>(bestY - ys) / split,
                          std::clamp(std::min(*bestX, *bestY), 0.0f, 1.0f)});
    }
    return result;
}

} // namespace detect
