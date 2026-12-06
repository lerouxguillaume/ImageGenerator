#pragma once
#include <cstdint>
#include <vector>

// Inpainting masks, as plain arrays: no image library, no model, so the rules
// are covered by the domain tests (docs/10_pipeline/inpainting.md).
//
// A mask is w*h floats, row by row; 1 = regenerate this pixel, 0 = keep the
// source image.
namespace inpaint {

// Width in pixels of the soft edge for an image of that size: 8 px at 512,
// 16 px at 1024.
int featherRadius(int w, int h);

// The widest soft edge that can be asked for, in pixels.
inline constexpr int kMaxFeather = 64;

// The soft edge of a run: `asked` pixels (0 = a hard edge, at most
// kMaxFeather), or the width for that size when `asked` is negative.
int featherRadiusFor(int w, int h, int asked);

// The mask as it comes from a file or a brush (8-bit grey, w*h bytes): above
// mid-grey = regenerate.
std::vector<float> fromGrey(const std::uint8_t* grey, int w, int h);

// True when nothing is to be regenerated.
bool isEmpty(const std::vector<float>& mask);

// The mask with a soft edge of `radius` pixels, all of it OUTSIDE the painted
// area: the painted area stays at 1 and the value falls to 0 over `radius`
// pixels around it. So what was painted is replaced entirely, and the join with
// the source image is a gradient, not a line.
std::vector<float> feather(const std::vector<float>& mask, int w, int h, int radius);

// The mask at the size of the latents (one cell per 8x8 pixels; w and h are
// multiples of 8): a cell is 1 when any of its pixels has a value above 0 in the
// feathered mask, else 0. Hard on purpose: a half-kept cell would be the average
// of two noisy latents, which blurs. The soft join is made on the pixels
// (pasteBack).
std::vector<float> toLatent(const std::vector<float>& feathered, int w, int h);

// The pixels of the painted area (mask above 0) replaced, in place, by the
// colours around it spread inward: a smooth fill with nothing left of what was
// there. `image` is w * h * channels bytes, interleaved; the pixels outside the
// area are not touched. An image painted all over becomes mid-grey.
void fillFromSurroundings(std::uint8_t* image, const std::vector<float>& mask,
                          int w, int h, int channels);

// After a denoising step: the cells outside the mask are put back to the source
// image noised to the level the step ends at (source + noise * sigma). x, source
// and noise are channels * lw * lh floats (channel planes one after the other),
// latentMask is lw * lh.
void keepOutside(std::vector<float>& x,
                 const std::vector<float>& source,
                 const std::vector<float>& noise,
                 float sigma,
                 const std::vector<float>& latentMask,
                 int channels);

// The generated image laid over the source through the feathered mask, in
// place: generated = mask * generated + (1 - mask) * source. Both are w * h *
// channels bytes, interleaved. Where the mask is 0 the bytes of the source are
// copied as they are.
void pasteBack(std::uint8_t* generated, const std::uint8_t* source,
               const std::vector<float>& feathered, int w, int h, int channels);

} // namespace inpaint
