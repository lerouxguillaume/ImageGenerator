#pragma once
#include "../detect/DetectTypes.hpp"

#include <cstdint>
#include <vector>

// The detailer: the faces (and hands) of a finished image redrawn one by one at
// the model's own size and laid back. These are its rules: what is redrawn,
// in which part of the image, through which mask. No image library and no
// model, so domain_tests covers them; sd/Detailer runs them.
// docs/10_pipeline/detailer.md
namespace detail {

enum class Kind { Face, Hand };
// "face" / "hand": the name in messages.
const char* kindName(Kind kind);

// Something worth redrawing, in pixels of the image. `box` is what is redrawn:
// larger than the points it was found from (a face's points stop at the
// eyebrows). `box.score` is the mean score of the points seen.
struct Region {
    Kind             kind = Kind::Face;
    detect::PixelBox box;
};

struct Options {
    bool faces = true;
    bool hands = false;
};

// A face needs this many of its 68 points seen, a hand of its 21.
inline constexpr int kMinFacePoints = 20;
inline constexpr int kMinHandPoints = 8;
// A box under this many pixels on a side is not a region.
inline constexpr float kMinSide = 8.0f;

// Two hand boxes that overlap more than this (intersection over union) are one
// hand: the detector can put both hands of a person on the same one.
inline constexpr float kSameHandOverlap = 0.4f;

// The regions of a pose in an image of that size: the faces first, then the
// hands, each kind from the largest to the smallest (a limit on how many are
// redrawn then keeps the main figures). Of two hands at the same place only the
// better seen is kept. Boxes are kept inside the image.
std::vector<Region> regionsOf(const detect::Pose& pose, int imageW, int imageH, const Options& options);

// The part of the image a region is redrawn in: the region with what is around
// it, so the model sees where the face sits.
struct Area {
    int left = 0, top = 0, width = 0, height = 0;
    bool operator==(const Area&) const = default;
};

// How much is shown around a region: the area is this many times its box.
inline constexpr float kContext = 2.0f;

// The area of a box: `context` times the box, widened or heightened to the
// shape of the run (runW x runH), centred on the box, moved to stay inside the
// image, and shrunk to the largest that fits when the image is too small for
// it. Throws std::invalid_argument on an empty box or a size under 1.
Area areaAround(const detect::PixelBox& box, int imageW, int imageH, int runW, int runH,
                float context = kContext);

// A region is redrawn only when its area is shown to the model enlarged at
// least this much: a face that already has its pixels gains nothing.
inline constexpr float kMinGain = 1.25f;
bool gains(const Area& area, int runW, int runH);

// The mask of a region inside its area, at w x h pixels (the area stretched to
// that size): w * h grey bytes, 255 inside the ellipse that fills the box, 0
// outside. What inpainting takes as its mask.
std::vector<std::uint8_t> areaMask(const detect::PixelBox& box, const Area& area, int w, int h);

} // namespace detail
