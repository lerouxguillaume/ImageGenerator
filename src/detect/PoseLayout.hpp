#pragma once
#include "DetectTypes.hpp"
#include "../failure/Failure.hpp"

#include <string>
#include <vector>

// From the points a keypoint model gives, in its own order, to a Person in the
// layout the pose ControlNets read. Headless, covered by domain_tests.
namespace detect {

// The layout this version knows: the 133 points of COCO-WholeBody (17 body, 6
// feet, 68 face, 21 per hand), as DWPose and RTMPose whole-body models give.
inline constexpr const char* kLayoutCocoWholeBody = "coco-wholebody-133";
inline constexpr std::size_t kCocoWholeBodyPoints = 133;

bool knownLayout(const std::string& layout);

// `points` in the order of COCO-WholeBody, positions in any unit (the result is
// in the same one). The body has no neck in that order: it is the middle of the
// two shoulders, seen only when both are (its score is the lower of the two).
// Person::box is left empty. An Input failure when there are not 133 points
// (the keypoint model is not one of that layout).
failure::Result<Person> personFromCocoWholeBody(const std::vector<Keypoint>& points);

} // namespace detect
