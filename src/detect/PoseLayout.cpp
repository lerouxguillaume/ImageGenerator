#include "PoseLayout.hpp"

#include <algorithm>
#include <stdexcept>

namespace detect {

namespace {

// COCO body order: nose, left eye, right eye, left ear, right ear, then left /
// right shoulder, elbow, wrist, hip, knee, ankle.
constexpr std::size_t kCocoLeftShoulder = 5, kCocoRightShoulder = 6;
constexpr std::size_t kFromNeck = 1000;
// For each point of BodyPoint, the COCO point it is.
constexpr std::array<std::size_t, kBodyPoints> kCocoOfBody{
    0, kFromNeck,
    6, 8, 10,      // right shoulder, elbow, wrist
    5, 7, 9,       // left
    12, 14, 16,    // right hip, knee, ankle
    11, 13, 15,    // left
    2, 1, 4, 3,    // right eye, left eye, right ear, left ear
};
constexpr std::size_t kFeetStart = 17, kFaceStart = 23, kLeftHandStart = 91, kRightHandStart = 112;

} // namespace

bool knownLayout(const std::string& layout) { return layout == kLayoutCocoWholeBody; }

failure::Result<Person> personFromCocoWholeBody(const std::vector<Keypoint>& points) {
    if (points.size() != kCocoWholeBodyPoints)
        return failure::input("pose: " + std::to_string(points.size()) + " points, expected "
                              + std::to_string(kCocoWholeBodyPoints));
    const Keypoint& left  = points[kCocoLeftShoulder];
    const Keypoint& right = points[kCocoRightShoulder];
    const Keypoint neck{(left.x + right.x) / 2.0f, (left.y + right.y) / 2.0f,
                        visible(left) && visible(right) ? std::min(left.score, right.score) : 0.0f};

    Person person;
    for (std::size_t i = 0; i < kBodyPoints; ++i)
        person.body[i] = kCocoOfBody[i] == kFromNeck ? neck : points[kCocoOfBody[i]];
    std::copy_n(points.begin() + kFeetStart,      kFootPoints, person.feet.begin());
    std::copy_n(points.begin() + kFaceStart,      kFacePoints, person.face.begin());
    std::copy_n(points.begin() + kLeftHandStart,  kHandPoints, person.leftHand.begin());
    std::copy_n(points.begin() + kRightHandStart, kHandPoints, person.rightHand.begin());
    return person;
}

} // namespace detect
