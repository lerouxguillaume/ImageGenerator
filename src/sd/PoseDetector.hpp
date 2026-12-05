#pragma once
#include "../detect/DetectTypes.hpp"
#include "../detect/DetectorCatalog.hpp"

#include <opencv2/opencv.hpp>
#include <stop_token>

// Finding the people of an image and their joints with a pose detector
// (detect/DetectorCatalog.hpp). The rules (geometry, decoding, the skeleton's
// layout) are the headless detect/ files; this one adds ONNX Runtime and
// OpenCV. docs/10_pipeline/detection.md
namespace sd {

// No more than this many people are given joints (the best boxes first).
inline constexpr std::size_t kMaxPeople = 8;

// The pose of the people in `bgr` (8-bit, 3 channels), positions as fractions
// of the image. Two models run one after the other, on the CPU: the first finds
// the people, the second the joints of each. When no person is found the joints
// are looked for in the whole image and Pose::personFound is false.
// The two sessions are created for the call and released before it returns.
// Returns an empty pose (no people, personFound false) when `stopToken` asked
// to stop, checked between two model runs. Throws std::runtime_error on an
// image or a model it cannot use, and lets Ort::Exception through.
detect::Pose detectPose(const cv::Mat& bgr, const detect::DetectorInfo& detector,
                        std::stop_token stopToken = {});

} // namespace sd
