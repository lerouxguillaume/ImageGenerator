#include "ColourPick.hpp"

#include <algorithm>
#include <cmath>

namespace colour {

namespace {

// What is no number (a page not laid out yet divides by 0) is the low end.
double within(double v) { return v > 0.0 ? std::min(v, 1.0) : 0.0; }

}  // namespace

std::uint32_t Pick::rgbOf(double hue, double strength, double light) {
    // Each channel is the light, less the strength as far as the hue is from
    // it on the circle.
    const auto channel = [&](double offset) {
        const double k     = std::fmod(offset + within(hue) * 6.0, 6.0);
        const double taken = std::clamp(std::min(k, 4.0 - k), 0.0, 1.0);
        const double v     = within(light) * (1.0 - within(strength) * taken);
        return static_cast<std::uint32_t>(std::lround(v * 255.0));
    };
    return channel(5.0) << 16 | channel(3.0) << 8 | channel(1.0);
}

bool Pick::set(std::uint32_t rgb) {
    rgb &= 0xFFFFFF;
    if (rgb == this->rgb()) return false;
    const double r      = ((rgb >> 16) & 0xFF) / 255.0;
    const double g      = ((rgb >> 8) & 0xFF) / 255.0;
    const double b      = (rgb & 0xFF) / 255.0;
    const double most   = std::max({r, g, b});
    const double spread = most - std::min({r, g, b});
    light_ = most;
    if (most > 0.0) strength_ = spread / most;
    if (spread > 0.0) {
        const double sixths = most == r   ? (g - b) / spread + (g < b ? 6.0 : 0.0)
                              : most == g ? (b - r) / spread + 2.0
                                          : (r - g) / spread + 4.0;
        hue_ = sixths / 6.0;
    }
    return true;
}

bool Pick::dragSquare(double strength, double light) {
    strength = within(strength);
    light    = within(light);
    if (strength == strength_ && light == light_) return false;
    strength_ = strength;
    light_    = light;
    return true;
}

bool Pick::dragHue(double hue) {
    hue = within(hue);
    if (hue == hue_) return false;
    hue_ = hue;
    return true;
}

}  // namespace colour
