#pragma once
// Making a control image from a photo, for a ControlNet. Edges are OpenCV
// only and immediate; a pose runs a detector (sd/PoseDetector.hpp, about a
// second on the CPU), so it is not for the UI thread.
#include "../../controlnet/ControlImageSpec.hpp"
#include "../../detect/DetectTypes.hpp"
#include "../../detect/PoseDrawing.hpp"
#include <opencv2/core.hpp>
#include <stop_token>
#include <string>

namespace sd {

// Default thresholds of the edge detection (controlnet::kCannyLow / kCannyHigh).
inline constexpr int kCannyLow  = controlnet::kCannyLow;
inline constexpr int kCannyHigh = controlnet::kCannyHigh;

// The control image a run of w x h pixels follows, made from the image given
// (BGR, 8 bits) as `spec` says: the one function behind the run, the card's
// preview and the headless flags. AsGiven returns the image as it is, at its
// own size (each pass resizes it to its own). A pose is detected in the image
// and drawn at w x h. Depth is estimated and drawn in greys at w x h. For both,
// `spec` has to name its detector (resolveControlSpec).
// An image of another shape than w x h is never stretched: it keeps its shape,
// centred, with black bars on two sides (controlnet::fitInside; for AsGiven the
// bars are added at the image's own size, controlnet::padToShape). Depth is the
// exception: the part of the map that has the run's shape is kept, centred
// (controlnet::cropToShape), unless the spec asks for the bars of before.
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

// The two halves of a control image, for a caller that keeps what was detected
// to draw it again at another size (the card's preview). makeControlImage() is
// the two in a row.
// What a detector found in the image given: nothing to find (a control image,
// edges), a pose, or a depth map.
using Detected = std::variant<std::monostate, detect::Pose, detect::DepthMap>;
// What the error says when no body joint is seen in the photo.
inline constexpr const char* kNoPoseFound = "No pose found in the control image: no body joint is seen in it";
// True when `spec` runs a detector (a pose, depth): about a second on the CPU.
bool needsDetector(const controlnet::ImageSpec& spec);
// The first half: what `spec` asks to find in `given`; std::monostate when it
// asks for nothing, and when `tools.stopToken` asked to stop. Throws
// std::runtime_error as makeControlImage() does.
Detected detectForControl(const cv::Mat& given, const controlnet::ImageSpec& spec,
                          const ControlImageTools& tools);
// The second half: the control image at w x h, from the image given and what
// was detected in it for this spec.
cv::Mat drawControlImage(const cv::Mat& given, const controlnet::ImageSpec& spec,
                         const Detected& detected, int w, int h);

// `spec` with what a run decides filled in: a pose without a detector gets the
// id of the first pose detector in `detectorDir`, and depth the same. The other specs are returned
// as they are. Throws std::runtime_error, saying why, when the detector asked
// for (or any, when none is named) is not there or cannot be used.
controlnet::ImageSpec resolveControlSpec(const controlnet::ImageSpec& spec, const std::string& detectorDir);

// The edges of `bgr` as a canny ControlNet reads them: white lines on black,
// w x h pixels (BGR, 8 bits). The photo is resized to w x h first, so the
// lines are one pixel wide at that size (the caller gives a w x h of the
// photo's shape: makeControlImage does). A gradient under `low` is
// never an edge, one over `high` always is, between the two only next to an
// edge: lower values give more lines. Throws std::runtime_error on an empty
// image or a size under 1.
cv::Mat cannyEdges(const cv::Mat& bgr, int w, int h, int low = kCannyLow, int high = kCannyHigh);

// A pose as a pose ControlNet reads it: the limbs, joints and (when asked for)
// hands and face of detect::layoutPose() on black, w x h pixels (BGR, 8 bits).
// Throws std::runtime_error on a size under 1.
cv::Mat drawPose(const detect::PoseDrawing& drawing, int w, int h);

} // namespace sd
