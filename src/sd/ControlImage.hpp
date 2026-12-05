#pragma once
// Making a control image from a photo, for a ControlNet. Edges are OpenCV
// only and immediate; a pose runs a detector (sd/PoseDetector.hpp, about a
// second on the CPU), so it is not for the UI thread.
#include "../controlnet/ControlImageSpec.hpp"
#include "../detect/DetectTypes.hpp"
#include "../detect/PoseDrawing.hpp"
#include <opencv2/opencv.hpp>
#include <stop_token>
#include <string>

namespace sd {

// Default thresholds of the edge detection (controlnet::kCannyLow / kCannyHigh).
inline constexpr int kCannyLow  = controlnet::kCannyLow;
inline constexpr int kCannyHigh = controlnet::kCannyHigh;

// The control image a run of w x h pixels follows, made from the image given
// (BGR, 8 bits) as `spec` says: the one function behind the run, the card's
// preview and the headless flags. AsGiven returns the image as it is, at its
// own size (each pass stretches it to its own). A pose is detected in the image
// and drawn at w x h (positions are fractions of the image, so a photo of
// another shape is stretched, as for edges); `spec` has to name its detector
// (resolveControlSpec).
// Returns an empty image when `tools.stopToken` asked to stop during a
// detection. Throws std::runtime_error on an empty image or a size under 1, a
// detector that cannot be used, or a photo in which no body joint is seen (the
// control image would be black, and the run an uncontrolled one).
struct ControlImageTools {
    std::string     detectorDir;   // the folder of the detectors
    std::stop_token stopToken;
};
cv::Mat makeControlImage(const cv::Mat& given, const controlnet::ImageSpec& spec, int w, int h,
                         const ControlImageTools& tools = {});

// The two halves of a pose control image, for a caller that keeps the pose to
// draw it again at another size (the card's preview). makeControlImage() is the
// two in a row.
// What the error says when no body joint is seen in the photo.
inline constexpr const char* kNoPoseFound = "No pose found in the control image: no body joint is seen in it";
// The pose of the people in `given`. An empty pose when `tools.stopToken` asked
// to stop. Throws std::runtime_error as makeControlImage() does.
detect::Pose detectControlPose(const cv::Mat& given, const controlnet::PoseOf& how,
                               const ControlImageTools& tools);
// That pose drawn at w x h.
cv::Mat drawControlPose(const detect::Pose& pose, const controlnet::PoseOf& how, int w, int h);

// `spec` with what a run decides filled in: a pose without a detector gets the
// id of the first pose detector in `detectorDir`. The other specs are returned
// as they are. Throws std::runtime_error, saying why, when the detector asked
// for (or any, when none is named) is not there or cannot be used.
controlnet::ImageSpec resolveControlSpec(const controlnet::ImageSpec& spec, const std::string& detectorDir);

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
