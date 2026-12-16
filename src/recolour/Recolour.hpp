#pragma once
#include <cstdint>
#include <vector>

// Recolouring a painted area of an image: its colour changed, its lighting
// kept. Plain arrays and arithmetic: no image library and no model, so
// domain_tests covers it.
namespace recolour {

// A colour in CIE L*a*b* (D65): L 0..100 is the lightness, a and b the colour.
struct Lab {
    float l = 0.0f, a = 0.0f, b = 0.0f;
};
Lab           labOf(std::uint8_t r, std::uint8_t g, std::uint8_t b);
// Back to 0xRRGGBB, each channel brought into 0..255.
std::uint32_t rgbOf(const Lab& lab);

// The pixels under `mask` take the colour `colour` (0xRRGGBB), in place.
//
// `image` is w * h * channels bytes, interleaved, its first three channels
// blue, green, red (as the pipeline holds its images); a fourth is left as it
// is. `mask` is w * h floats: 1 = recoloured entirely, 0 = left alone, between
// the two = a blend (the soft edge).
//
// Every pixel becomes the target colour under more or less light, as the
// "Color" of photo editors: nothing of its own colour stays, so a pattern of
// two colours becomes two shades of one. Until QA pass 42 each kept its
// difference in colour from the area's mean, and a red cloth made navy came
// out violet.
// The mean lightness of the area (where the mask is at least 0.5) becomes the
// target's, and each pixel keeps its own difference from that mean: the folds
// and the shadows stay. On a colour darker than the area that difference is
// made smaller, as dark things have fainter lights. A result too vivid for a
// screen is made less vivid, its lightness kept. An empty mask changes nothing.
void apply(std::uint8_t* image, const std::vector<float>& mask, int w, int h, int channels,
           std::uint32_t colour);

} // namespace recolour
