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
bool displayable(const Linear& c) {
    constexpr float e = 0.002f;
    return c.r >= -e && c.r <= 1.0f + e && c.g >= -e && c.g <= 1.0f + e && c.b >= -e && c.b <= 1.0f + e;
}

// A colour a screen cannot show is brought back by making it less vivid, its
// lightness and its hue kept: cutting each channel at 0 or 255 instead would
// change the lightness, which is the lighting this file is there to keep.
Lab withinGamut(Lab lab) {
    if (displayable(linearOf(lab))) return lab;
    float low = 0.0f, high = 1.0f;   // how much of the colour is kept
    for (int i = 0; i < 10; ++i) {
        const float mid = (low + high) / 2.0f;
        (displayable(linearOf({lab.l, lab.a * mid, lab.b * mid})) ? low : high) = mid;
    }
    return {lab.l, lab.a * low, lab.b * low};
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

    // The mean colour of the area, in Lab.
    double sumL = 0.0, sumA = 0.0, sumB = 0.0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < pixels; ++i) {
        if (mask[i] < 0.5f) continue;
        const Lab p = labOf(image[i * ch + 2], image[i * ch + 1], image[i * ch]);
        sumL += p.l; sumA += p.a; sumB += p.b;
        ++count;
    }
    if (count == 0) return;
    const Lab mean{static_cast<float>(sumL / static_cast<double>(count)),
                   static_cast<float>(sumA / static_cast<double>(count)),
                   static_cast<float>(sumB / static_cast<double>(count))};
    const Lab target = labOf(static_cast<std::uint8_t>((colour >> 16) & 0xFF),
                             static_cast<std::uint8_t>((colour >> 8) & 0xFF),
                             static_cast<std::uint8_t>(colour & 0xFF));

    // How much of each pixel's difference from the mean is kept: all of it on a
    // lighter colour; on a darker one less, as a dark cloth has fainter lights
    // and shadows than a pale one under the same lamp. Kept whole, the lights
    // of a pale area made navy came out periwinkle (QA pass 16). The ratio is
    // of L + 16: a light multiplied by k multiplies that by the cube root of
    // k, whatever the colour.
    const float tone = std::min(1.0f, (target.l + 16.0f) / (mean.l + 16.0f));

    for (std::size_t i = 0; i < pixels; ++i) {
        const float m = std::clamp(mask[i], 0.0f, 1.0f);
        if (m <= 0.0f) continue;
        std::uint8_t* px = image + i * ch;
        const Lab p = labOf(px[2], px[1], px[0]);
        const Lab moved{std::clamp(target.l + tone * (p.l - mean.l), 0.0f, 100.0f),
                        target.a + tone * (p.a - mean.a), target.b + tone * (p.b - mean.b)};
        const std::uint32_t rgb = rgbOf(withinGamut(moved));
        const float bgr[3] = {static_cast<float>(rgb & 0xFF), static_cast<float>((rgb >> 8) & 0xFF),
                              static_cast<float>((rgb >> 16) & 0xFF)};
        for (int k = 0; k < 3; ++k)
            px[k] = static_cast<std::uint8_t>(
                std::clamp(std::lround(m * bgr[k] + (1.0f - m) * static_cast<float>(px[k])), 0L, 255L));
    }
}

} // namespace recolour
