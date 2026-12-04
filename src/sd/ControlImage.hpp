#pragma once
// Making a control image from a photo, for a ControlNet. OpenCV only, no ONNX
// Runtime: the window can call it to show the control image before a run.
#include <opencv2/opencv.hpp>

namespace sd {

// Default thresholds of the edge detection, as the usual canny preprocessors.
inline constexpr int kCannyLow  = 100;
inline constexpr int kCannyHigh = 200;

// The edges of `bgr` as a canny ControlNet reads them: white lines on black,
// w x h pixels (BGR, 8 bits). The photo is stretched to w x h first, so the
// lines are one pixel wide at the size of the run. A gradient under `low` is
// never an edge, one over `high` always is, between the two only next to an
// edge: lower values give more lines. Throws std::runtime_error on an empty
// image or a size under 1.
cv::Mat cannyEdges(const cv::Mat& bgr, int w, int h, int low = kCannyLow, int high = kCannyHigh);

} // namespace sd
