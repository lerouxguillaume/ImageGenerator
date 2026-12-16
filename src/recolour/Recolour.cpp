#include "Recolour.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace recolour {

namespace {

// D65 white point.
constexpr float kXn = 0.95047f, kYn = 1.0f, kZn = 1.08883f;

float toLinear(float c) {
    return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
}
float toSrgb(float c) {
    return c <= 0.0031308f ? c * 12.92f : 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
}
float labF(float t) {
    constexpr float d = 6.0f / 29.0f;
    return t > d * d * d ? std::cbrt(t) : t / (3.0f * d * d) + 4.0f / 29.0f;
}
float labFInverse(float t) {
    constexpr float d = 6.0f / 29.0f;
    return t > d ? t * t * t : 3.0f * d * d * (t - 4.0f / 29.0f);
}
std::uint8_t toByte(float c) {
    return static_cast<std::uint8_t>(std::clamp(std::lround(toSrgb(std::clamp(c, 0.0f, 1.0f)) * 255.0f), 0L, 255L));
}

struct Linear { float r, g, b; };
Linear linearOf(const Lab& lab) {
    const float fy = (lab.l + 16.0f) / 116.0f;
    const float fx = fy + lab.a / 500.0f;
    const float fz = fy - lab.b / 200.0f;
    const float x = kXn * labFInverse(fx), y = kYn * labFInverse(fy), z = kZn * labFInverse(fz);
    return { 3.2404542f * x - 1.5371385f * y - 0.4985314f * z,
            -0.9692660f * x + 1.8760108f * y + 0.0415560f * z,
             0.0556434f * x - 0.2040259f * y + 1.0572252f * z};
}

// The luminance of a lightness.
float luminanceOf(float l) { return kYn * labFInverse((l + 16.0f) / 116.0f); }

// `colour` (of luminance `own`) under the light that gives it the luminance
// `y`: its channels multiplied, which keeps its hue. One that a screen cannot
// show is brought back towards the grey of that luminance: cutting the channel
// at 1 instead would change the lightness, which is the lighting this file is
// there to keep. Black has no colour to light: it gives the grey.
Linear underLight(const Linear& colour, float own, float y) {
    if (own <= 1e-6f) return {y, y, y};
    const float  k = y / own;
    const Linear lit{colour.r * k, colour.g * k, colour.b * k};
    const float  most = std::max({lit.r, lit.g, lit.b});
    if (most <= 1.0f) return lit;
    const float kept = std::max(0.0f, (1.0f - y) / (most - y));
    return {y + kept * (lit.r - y), y + kept * (lit.g - y), y + kept * (lit.b - y)};
}

} // namespace

Lab labOf(std::uint8_t r8, std::uint8_t g8, std::uint8_t b8) {
    const float r = toLinear(static_cast<float>(r8) / 255.0f);
    const float g = toLinear(static_cast<float>(g8) / 255.0f);
    const float b = toLinear(static_cast<float>(b8) / 255.0f);
    const float x = 0.4124564f * r + 0.3575761f * g + 0.1804375f * b;
    const float y = 0.2126729f * r + 0.7151522f * g + 0.0721750f * b;
    const float z = 0.0193339f * r + 0.1191920f * g + 0.9503041f * b;
    const float fx = labF(x / kXn), fy = labF(y / kYn), fz = labF(z / kZn);
    return {116.0f * fy - 16.0f, 500.0f * (fx - fy), 200.0f * (fy - fz)};
}

std::uint32_t rgbOf(const Lab& lab) {
    const Linear c = linearOf(lab);
    return (static_cast<std::uint32_t>(toByte(c.r)) << 16) | (static_cast<std::uint32_t>(toByte(c.g)) << 8)
         | static_cast<std::uint32_t>(toByte(c.b));
}

void apply(std::uint8_t* image, const std::vector<float>& mask, int w, int h, int channels,
           std::uint32_t colour) {
    if (channels < 3) return;
    const auto        ch     = static_cast<std::size_t>(channels);
    const std::size_t pixels = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);

    // The mean lightness of the area.
    double sumL = 0.0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        if (mask[i] < 0.5f) continue;
        sumL += labOf(image[i * ch + 2], image[i * ch + 1], image[i * ch]).l;
        ++count;
    }
    if (count == 0) return;
    const float mean   = static_cast<float>(sumL / static_cast<double>(count));
    const Lab   target = labOf(static_cast<std::uint8_t>((colour >> 16) & 0xFF),
                               static_cast<std::uint8_t>((colour >> 8) & 0xFF),
                               static_cast<std::uint8_t>(colour & 0xFF));
    const Linear asked = linearOf(target);
    const float  own   = luminanceOf(target.l);

    // How much of each pixel's difference from the mean is kept: all of it on a
    // lighter colour; on a darker one less, as a dark cloth has fainter lights
    // and shadows than a pale one under the same lamp. Kept whole, the lights
    // of a pale area made navy came out periwinkle (QA pass 16). The ratio is
    // of L + 16: a light multiplied by k multiplies that by the cube root of
    // k, whatever the colour.
    const float tone = std::min(1.0f, (target.l + 16.0f) / (mean + 16.0f));

    for (std::size_t i = 0; i < pixels; ++i) {
        const float m = std::clamp(mask[i], 0.0f, 1.0f);
        if (m <= 0.0f) continue;
        std::uint8_t* px = image + i * ch;
        const float l  = labOf(px[2], px[1], px[0]).l;
        const float y  = luminanceOf(std::clamp(target.l + tone * (l - mean), 0.0f, 100.0f));
        const Linear lit = underLight(asked, own, y);
        const float  bgr[3] = {static_cast<float>(toByte(lit.b)), static_cast<float>(toByte(lit.g)),
                               static_cast<float>(toByte(lit.r))};
        for (int k = 0; k < 3; ++k)
            px[k] = static_cast<std::uint8_t>(
                std::clamp(std::lround(m * bgr[k] + (1.0f - m) * static_cast<float>(px[k])), 0L, 255L));
    }
}

} // namespace recolour
