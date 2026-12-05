#pragma once
#include "DetectTypes.hpp"

#include <nlohmann/json.hpp>
#include <optional>

// A pose as JSON: what --headless-detect --json writes, and what a detection
// is compared with in the checks. Headless, covered by domain_tests.
namespace detect {

// {"personFound": true, "people": [{"box": [x0, y0, x1, y1, score],
//   "body": [[x, y, score], ...18], "leftHand": [...21], "rightHand": [...21],
//   "face": [...68], "feet": [...6]}]}, positions as fractions of the image.
nlohmann::json poseToJson(const Pose& pose);

// nullopt when the text is not such an object, or a list has the wrong number
// of points.
std::optional<Pose> poseFromJson(const nlohmann::json& j);

} // namespace detect
