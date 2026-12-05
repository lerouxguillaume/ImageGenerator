#pragma once
#include "../detect/DetectTypes.hpp"
#include "../detect/DetectorCatalog.hpp"

#include <opencv2/opencv.hpp>
#include <stop_token>

// Estimating how near each part of an image is with a depth detector
// (detect/DetectorCatalog.hpp). The rules (the size the model is given, its
// output as 0 to 1) are the headless detect/DepthFit; this file adds ONNX
// Runtime and OpenCV. docs/10_pipeline/detection.md
namespace sd {

// The depth of `bgr` (8-bit, 3 channels), at the size the model works at. One
// model, on the CPU; its session is created for the call and released before
// it returns. Returns an empty map (no size) when `stopToken` asked to stop
// before the model ran. Throws std::runtime_error on an image or a model it
// cannot use, and lets Ort::Exception through.
detect::DepthMap detectDepth(const cv::Mat& bgr, const detect::DetectorInfo& detector,
                             std::stop_token stopToken = {});

// A depth map as a depth ControlNet reads it: greys, white for the nearest,
// stretched to w x h pixels (BGR, 8 bits). Throws std::runtime_error on an
// empty map or a size under 1.
cv::Mat drawDepth(const detect::DepthMap& depth, int w, int h);

} // namespace sd
