#pragma once
// What an Edit starts with (the "Edit" button on an image), and the range of
// its strength. Headless.
#include "../slider/SliderValue.hpp"

namespace edit {

// The strength a new Edit starts with: the one of the panel, unless it is at an
// end of its range, where an Edit is not one: at 0 the source comes back as it
// is, at 1 nothing of it is kept. Then the middle.
inline constexpr float kStartStrength = 0.5f;
constexpr float startStrength(float current) {
    return current <= 0.0f || current >= 1.0f ? kStartStrength : current;
}

// How much may change: under 0.05 no step is left to run.
inline constexpr slider::Range kStrengthRange{0.05, 1.0, 0.05};

} // namespace edit
