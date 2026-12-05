#pragma once
#include "DetectTypes.hpp"

// The geometry between an image and the fixed-size input of a detector, both
// ways. Headless, covered by domain_tests. docs/10_pipeline/detection.md
namespace detect {

// An image fitted inside a square (or any w x h) input without changing its
// shape: shrunk or enlarged by `ratio`, placed at the top left, the rest of the
// input filled with a plain colour.
struct Letterbox {
    float ratio    = 1.0f;   // input pixels per image pixel
    int   contentW = 0;      // the part of the input the image covers
    int   contentH = 0;
};

// Throws std::invalid_argument on a size under 1.
Letterbox letterbox(int imageW, int imageH, int inputW, int inputH);

// A box found in the letterboxed input, back in pixels of the image and kept
// inside it.
PixelBox toImage(const PixelBox& inInput, const Letterbox& fit, int imageW, int imageH);

// The part of the image a keypoint model is shown for one person: the person's
// box enlarged by `padding` around its centre, then widened or heightened to
// the shape of the model's input. It may reach outside the image (shown black).
struct Crop {
    float left   = 0.0f;   // image pixels
    float top    = 0.0f;
    float width  = 0.0f;
    float height = 0.0f;
};

// Throws std::invalid_argument on an empty box or an input size under 1.
Crop personCrop(const PixelBox& box, int inputW, int inputH, float padding);

// A point given in pixels of the model's input, back in pixels of the image.
PixelPoint toImage(const PixelPoint& inInput, const Crop& crop, int inputW, int inputH);

} // namespace detect
