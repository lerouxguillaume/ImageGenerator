#include "PoseDrawing.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace detect {

namespace {

// The 17 limbs of the OpenPose body, as pairs of BodyPoint, each with the
// colour of the same rank below.
constexpr std::array<std::array<std::size_t, 2>, 17> kLimbs{{
    {Neck, RightShoulder}, {Neck, LeftShoulder},
    {RightShoulder, RightElbow}, {RightElbow, RightWrist},
    {LeftShoulder, LeftElbow}, {LeftElbow, LeftWrist},
    {Neck, RightHip}, {RightHip, RightKnee}, {RightKnee, RightAnkle},
    {Neck, LeftHip}, {LeftHip, LeftKnee}, {LeftKnee, LeftAnkle},
    {Neck, Nose}, {Nose, RightEye}, {RightEye, RightEar}, {Nose, LeftEye}, {LeftEye, LeftEar},
}};
// One colour per body point; limb i takes colour i.
constexpr std::array<Rgb, kBodyPoints> kColors{{
    {255, 0, 0}, {255, 85, 0}, {255, 170, 0}, {255, 255, 0}, {170, 255, 0}, {85, 255, 0},
    {0, 255, 0}, {0, 255, 85}, {0, 255, 170}, {0, 255, 255}, {0, 170, 255}, {0, 85, 255},
    {0, 0, 255}, {85, 0, 255}, {170, 0, 255}, {255, 0, 255}, {255, 0, 170}, {255, 0, 85},
}};
// A hand: the wrist to the base of each finger, then along the finger.
constexpr std::array<std::array<std::size_t, 2>, 20> kHandEdges{{
    {0, 1}, {1, 2}, {2, 3}, {3, 4}, {0, 5}, {5, 6}, {6, 7}, {7, 8}, {0, 9}, {9, 10},
    {10, 11}, {11, 12}, {0, 13}, {13, 14}, {14, 15}, {15, 16}, {0, 17}, {17, 18}, {18, 19}, {19, 20},
}};
constexpr float kLimbShade     = 0.6f;   // limbs are darker than their joints
constexpr float kLimbHalfWidth = 4.0f;
constexpr float kJointRadius   = 4.0f;
constexpr float kHandLineWidth = 2.0f;
constexpr float kHandDotRadius = 3.0f;
constexpr float kFaceDotRadius = 3.0f;

// A fully saturated, fully bright colour of this hue (0 to 1 around the wheel).
Rgb hueColor(float hue) {
    const float h = (hue - std::floor(hue)) * 6.0f;
    const int   sector = static_cast<int>(h) % 6;
    const auto  rise = static_cast<std::uint8_t>(std::lround((h - std::floor(h)) * 255.0f));
    const auto  fall = static_cast<std::uint8_t>(255 - rise);
    switch (sector) {
        case 0:  return {255, rise, 0};
        case 1:  return {fall, 255, 0};
        case 2:  return {0, 255, rise};
        case 3:  return {0, fall, 255};
        case 4:  return {rise, 0, 255};
        default: return {255, 0, fall};
    }
}

Rgb shaded(Rgb c, float factor) {
    const auto f = [&](std::uint8_t v) { return static_cast<std::uint8_t>(static_cast<float>(v) * factor); };
    return {f(c.r), f(c.g), f(c.b)};
}

} // namespace

float thicknessFor(int width, int height) {
    const int longSide = std::max(width, height);
    return longSide < 500 ? 1.0f : longSide < 1000 ? 2.0f : longSide < 2000 ? 3.0f : 4.0f;
}

PoseDrawing layoutPose(const Pose& pose, int width, int height, const DrawOptions& options) {
    if (width < 1 || height < 1) throw std::invalid_argument("layoutPose: a size under 1");
    const float w = static_cast<float>(width), h = static_cast<float>(height);
    const float thickness = options.thickness > 0.0f ? options.thickness : thicknessFor(width, height);

    PoseDrawing drawing;
    // All the limbs of everybody first, then all the joints: a joint is never
    // hidden by somebody else's limb.
    for (const Person& person : pose.people) {
        for (std::size_t i = 0; i < kLimbs.size(); ++i) {
            const Keypoint& a = person.body[kLimbs[i][0]];
            const Keypoint& b = person.body[kLimbs[i][1]];
            if (!visible(a) || !visible(b)) continue;
            drawing.limbs.push_back({a.x * w, a.y * h, b.x * w, b.y * h,
                                     kLimbHalfWidth * thickness, shaded(kColors[i], kLimbShade)});
        }
    }
    for (const Person& person : pose.people) {
        for (std::size_t i = 0; i < kBodyPoints; ++i) {
            const Keypoint& k = person.body[i];
            if (visible(k)) drawing.joints.push_back({k.x * w, k.y * h, kJointRadius * thickness, kColors[i]});
        }
        if (options.hands) {
            for (const auto* hand : {&person.leftHand, &person.rightHand}) {
                for (std::size_t e = 0; e < kHandEdges.size(); ++e) {
                    const Keypoint& a = (*hand)[kHandEdges[e][0]];
                    const Keypoint& b = (*hand)[kHandEdges[e][1]];
                    if (!visible(a) || !visible(b)) continue;
                    drawing.handLines.push_back(
                        {a.x * w, a.y * h, b.x * w, b.y * h, kHandLineWidth * thickness,
                         hueColor(static_cast<float>(e) / static_cast<float>(kHandEdges.size()))});
                }
                for (const Keypoint& k : *hand)
                    if (visible(k))
                        drawing.handDots.push_back({k.x * w, k.y * h, kHandDotRadius * thickness, {0, 0, 255}});
            }
        }
        if (options.face) {
            for (const Keypoint& k : person.face)
                if (visible(k))
                    drawing.faceDots.push_back({k.x * w, k.y * h, kFaceDotRadius * thickness, {255, 255, 255}});
        }
    }
    return drawing;
}

} // namespace detect
