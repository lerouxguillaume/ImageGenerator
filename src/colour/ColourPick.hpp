#pragma once
// A colour chosen by eye: the square (how strong across, how light upwards)
// and the hue bar of the window's picker, and the colours ready for a click
// (QA pass 42: six hex digits asked for a code nobody knows). The colour
// itself belongs to who asks (edit::Session); this holds where the handles
// are, which a colour alone does not say: a grey has no hue and black has no
// strength either, so both are kept from before, and the handles do not jump
// when a drag passes there. Covered by domain_tests.
#include <array>
#include <cstdint>
#include <string_view>

namespace colour {

struct Ready {
    std::string_view name;
    std::uint32_t    rgb;
};
// Colours of cloth and of things more than of a screen: what is recoloured is
// a garment, hair, a wall.
inline constexpr std::array<Ready, 10> kReady{{
    {"Red", 0xC62828},
    {"Orange", 0xE8752A},
    {"Yellow", 0xF2C230},
    {"Green", 0x2E8B45},
    {"Blue", 0x2040C0},
    {"Purple", 0x7B3FA8},
    {"Pink", 0xE883AE},
    {"Brown", 0x7A4A2B},
    {"White", 0xF5F5F5},
    {"Black", 0x1A1A1A},
}};

class Pick {
public:
    // Each from 0 to 1. A hue of 1 is the red of 0, at the bar's other end.
    double hue() const { return hue_; }
    double strength() const { return strength_; }
    double light() const { return light_; }

    std::uint32_t rgb() const { return rgbOf(hue_, strength_, light_); }
    // The hue at its strongest: the square's corner.
    std::uint32_t pure() const { return rgbOf(hue_, 1.0, 1.0); }

    // A colour from elsewhere (typed, a ready one). The one already held moves
    // nothing. True when it changed.
    bool set(std::uint32_t rgb);

    // The handles dragged; past an end is that end. True when one moved.
    bool dragSquare(double strength, double light);
    bool dragHue(double hue);

    static std::uint32_t rgbOf(double hue, double strength, double light);

private:
    double hue_      = 0.0;
    double strength_ = 0.0;
    double light_    = 0.0;
};

}  // namespace colour
