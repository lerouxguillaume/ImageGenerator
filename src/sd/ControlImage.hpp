#pragma once
// Making a control image from a photo, for a ControlNet. OpenCV only, no ONNX
// Runtime: the window can call it to show the control image before a run.
#include "../controlnet/ControlImageSpec.hpp"
#include "../detect/PoseDrawing.hpp"
#include <opencv2/opencv.hpp>

namespace sd {

// Default thresholds of the edge detection (controlnet::kCannyLow / kCannyHigh).
inline constexpr int kCannyLow  = controlnet::kCannyLow;
inline constexpr int kCannyHigh = controlnet::kCannyHigh;

// The control image a run of w x h pixels follows, made from the image given
// (BGR, 8 bits) as `spec` says: the one function behind the run, the card's
// preview and the headless flags. AsGiven returns the image as it is, at its
// own size (each pass stretches it to its own). Throws std::runtime_error on an
// empty image or a size under 1.
cv::Mat makeControlImage(const cv::Mat& given, const controlnet::ImageSpec& spec, int w, int h);

// The edges of `bgr` as a canny ControlNet reads them: white lines on black,
// w x h pixels (BGR, 8 bits). The photo is stretched to w x h first, so the
// lines are one pixel wide at the size of the run. A gradient under `low` is
// never an edge, one over `high` always is, between the two only next to an
// edge: lower values give more lines. Throws std::runtime_error on an empty
// image or a size under 1.
cv::Mat cannyEdges(const cv::Mat& bgr, int w, int h, int low = kCannyLow, int high = kCannyHigh);

// A pose as a pose ControlNet reads it: the limbs, joints and (when asked for)
// hands and face of detect::layoutPose() on black, w x h pixels (BGR, 8 bits).
// Throws std::runtime_error on a size under 1.
cv::Mat drawPose(const detect::PoseDrawing& drawing, int w, int h);

} // namespace sd
