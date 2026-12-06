#pragma once
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "../enum/enums.hpp"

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
// multiples of 8), graded: a cell is 1 when one of its pixels is painted (the
// painted area is replaced entirely), 0 when the soft edge does not touch it,
// and in between the mean of the soft edge over the cell. The value is not a
// mix of two latents (that blurs): it says for which part of the steps the
// cell is free (keepOutside). So the soft edge is one picture that goes from
// the source to the new content, not two pictures faded into each other.
std::vector<float> toLatent(const std::vector<float>& feathered, int w, int h);

// The pixels of the painted area (mask above 0) replaced, in place, by the
// colours around it spread inward: a smooth fill with nothing left of what was
// there. `image` is w * h * channels bytes, interleaved; the pixels outside the
// area are not touched. An image painted all over becomes mid-grey.
void fillFromSurroundings(std::uint8_t* image, const std::vector<float>& mask,
                          int w, int h, int channels);

// The pixels of the painted area replaced, in place, by one colour: `colour` is
// 0xRRGGBB, and the image's first three channels are blue, green, red (as the
// pipeline holds its images). A fourth channel is left as it is.
void fillWithColour(std::uint8_t* image, const std::vector<float>& mask,
                    int w, int h, int channels, std::uint32_t colour);

// The pixels of the painted area replaced, in place, by random values, one per
// channel. The generator is this function's own and starts from the same
// state at each call: the same mask gives the same pixels, so a run with this
// fill is made again from its seed alone, and the run's own draws are not
// shifted. A fourth channel is left as it is.
void fillWithNoise(std::uint8_t* image, const std::vector<float>& mask,
                   int w, int h, int channels);

// What the painted area starts from, as written in the generation data and
// on the command line: "" (the source as it is), "surroundings", "colour",
// "noise". An unknown name gives nothing.
const char* maskFillId(MaskFill fill);
std::optional<MaskFill> maskFillFromId(std::string_view id);

// The noise fill is random pixels: the run only draws over them at a high
// strength. Below this one the card says so (at 0.75 a grain stays, at 0.25
// the noise itself: QA pass 16).
inline constexpr float kNoiseFillMinStrength = 0.9f;

// The colour of a plain fill when none is given: mid-grey.
inline constexpr std::uint32_t kDefaultFillColour = 0x808080;

// A colour as six hex digits, with or without '#' in front: 0xRRGGBB. Anything
// else gives nothing.
std::optional<std::uint32_t> colourFromHex(std::string_view text);
// Six lower-case hex digits, no '#'.
std::string hexOfColour(std::uint32_t colour);

// After a denoising step: the cells still held are put back to the source
// image noised to the level the step ends at (source + noise * sigma). A cell is
// held while its mask value is at most `remaining`, the part of the pass's steps
// still to run after this one (1 - done / total; 0 after the last). So a cell at
// 0 is the source to the end, a cell at 1 is never held, and a cell at 0.3 is
// held for the first 70 % of the steps and drawn freely, from the source at that
// noise level, for the last 30 %: the nearer the kept image, the less it
// changes. x, source and noise are channels * lw * lh floats (channel planes one
// after the other), latentMask is lw * lh.
void keepOutside(std::vector<float>& x,
                 const std::vector<float>& source,
                 const std::vector<float>& noise,
                 float sigma,
                 const std::vector<float>& latentMask,
                 int channels,
                 float remaining);

// The generated image laid over the source through the feathered mask, in
// place: generated = mask * generated + (1 - mask) * source. Both are w * h *
// channels bytes, interleaved. Where the mask is 0 the bytes of the source are
// copied as they are.
void pasteBack(std::uint8_t* generated, const std::uint8_t* source,
               const std::vector<float>& feathered, int w, int h, int channels);

} // namespace inpaint
