#pragma once
#include "../enum/enums.hpp"
#include "../size/ImageSize.hpp"
#include <string>

// Outpainting: an image extended on one or several sides, the added band drawn
// by an inpainting run (docs/10_pipeline/inpainting.md). Here the rule that
// says how large the canvas is and where the source sits in it. No image
// library and no model, so domain_tests covers it.
namespace outpaint {

// Pixels added on each side, at the size of the run.
struct Sides {
    int left   = 0;
    int top    = 0;
    int right  = 0;
    int bottom = 0;
    bool operator==(const Sides&) const = default;
    bool any() const { return left > 0 || top > 0 || right > 0 || bottom > 0; }
};

// The most that can be asked for on one side.
inline constexpr int kMaxExtend = 2048;

struct Plan {
    imagesize::Size base;     // the source as an Edit would run it (imagesize::forSource)
    imagesize::Size canvas;   // the image that is run: the base and what is added
    int             x = 0;    // where the base sits in the canvas
    int             y = 0;
    Sides           added;    // what is added in the end; may be less than asked
    bool operator==(const Plan&) const = default;
    // Something asked did not fit, or was rounded.
    bool differsFrom(const Sides& asked) const { return !(added == asked); }
};

// The canvas for a source of that size extended by `asked`.
// - The source is first taken to the size an Edit runs it at.
// - Each side asked is rounded to a multiple of imagesize::kStep; one that was
//   asked gets at least one step. Negative = 0.
// - The canvas stays within what the family takes (longest side, most pixels):
//   what is added is reduced, one step at a time from the largest, never the
//   source. So `added` can be all zeros: the image cannot be extended.
Plan plan(int sourceW, int sourceH, Sides asked, ModelType type);

// The soft edge of an extension when none is asked, in pixels for a canvas of
// that size: 48 at 512, 64 at 1024. Wider than a painted area's
// (inpaint::featherRadius): at 8 px the join showed as a line in a meadow
// (trial of 2026-12-06), at 48 it did not.
int featherRadius(int w, int h);

// The strength an extension starts from in the window: lower, the smooth
// colours the band starts from come back as a blur; at 1 the image's subject is
// drawn a second time (same trial).
inline constexpr float kStartStrength = 0.9f;

// "256 px on the right", "128 px on the left, 64 px at the top"; empty when
// nothing is added.
std::string describe(const Sides& sides);

} // namespace outpaint
