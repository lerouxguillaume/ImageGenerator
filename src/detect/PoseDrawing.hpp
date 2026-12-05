#pragma once
#include "DetectTypes.hpp"

#include <cstdint>
#include <vector>

// A pose as the picture a pose ControlNet reads: coloured limbs and dots on
// black, in the colours and order of OpenPose. This file says what to draw and
// where, in pixels; drawing it is sd::drawPose (OpenCV). Headless, covered by
// domain_tests. docs/10_pipeline/detection.md
namespace detect {

struct Rgb {
    std::uint8_t r = 0, g = 0, b = 0;
    bool operator==(const Rgb&) const = default;
};

// A limb: a filled ellipse whose long axis goes from one joint to the other.
struct Limb {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    float halfWidth = 0.0f;   // the short half-axis
    Rgb   color;
};
struct Dot {
    float x = 0.0f, y = 0.0f, radius = 0.0f;
    Rgb   color;
};
struct Line {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f;
    float width = 0.0f;
    Rgb   color;
};

// Drawn in this order: limbs, joints, then hand lines, hand points, face points.
struct PoseDrawing {
    std::vector<Limb> limbs;
    std::vector<Dot>  joints;
    std::vector<Line> handLines;
    std::vector<Dot>  handDots;
    std::vector<Dot>  faceDots;
};

struct DrawOptions {
    bool  hands = false;
    bool  face  = false;
    // Thickness of the drawing, as a multiple of the original OpenPose drawing
    // (limbs 4 pixels thick, joints of radius 4). 0 = from the size:
    // thicknessFor().
    float thickness = 0.0f;
};

// The thickness the SDXL pose ControlNet in use was trained with
// (xinsir/controlnet-openpose-sdxl-1.0): 1 under 500 pixels on the long side, 2
// under 1000, 3 under 2000, 4 from there.
float thicknessFor(int width, int height);

// What to draw for `pose` on an image of width x height pixels. Points that are
// not visible (detect::visible) are left out, with the limbs that end on them.
// Throws std::invalid_argument on a size under 1.
PoseDrawing layoutPose(const Pose& pose, int width, int height, const DrawOptions& options = {});

} // namespace detect
