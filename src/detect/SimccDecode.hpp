#pragma once
#include "DetectTypes.hpp"
#include "../failure/Failure.hpp"

#include <cstddef>
#include <vector>

// The output of a SimCC keypoint model (RTMPose, DWPose) turned into points.
// Headless, covered by domain_tests.
namespace detect {

// For each of `points` keypoints the model gives one row of `xBins` scores
// along the width and one of `yBins` along the height; the keypoint is at the
// best bin of each. A bin is 1 / `split` of a pixel of the model's input.
// Returns the points in pixels of the model's input, with the lower of the two
// best scores as confidence (kept in 0 to 1). An Input failure when the model
// gives no bin (its file is not what the description says). Throws
// std::logic_error on no data or a split that is not positive: the caller's to
// give.
failure::Result<std::vector<PixelPoint>> decodeSimcc(const float* xScores, std::size_t xBins,
                                    const float* yScores, std::size_t yBins,
                                    std::size_t points, float split);

} // namespace detect
