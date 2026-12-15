#pragma once
// A value set with a slider and with the field beside it (roadmap.md,
// "Sliders: a typed value beside each"; decided with Guillaume, 2026-12-13).
// The rules are here, without a window:
//  - a drag puts the value on a step of the slider;
//  - a typed value may fall between two steps (a hires scale of 1.125), and
//    one outside the range goes to the nearest end;
//  - a typed value may also go under the slider's low end, when the range
//    says how far (a LoRA at -0.5): the handle then stays at that end;
//  - a comma is read as a decimal point;
//  - what is not a number changes nothing: the field puts the value back.
// The slider itself takes no key (decided 2026-12-08): the field does.
// Covered by domain_tests.
#include <string>
#include <string_view>

namespace slider {

struct Range {
    double min  = 0.0;
    double max  = 1.0;
    double step = 0.05;   // of a drag; over 0
    bool   whole = false; // only whole numbers: a typed 12.5 is 13 (a count of steps)
    double below = 0.0;   // how far under min a value that is not dragged may be; not under 0
};

class Value {
public:
    // `range` is made sound first (max over min, a step over 0), and `value`
    // taken into it.
    Value(Range range, double value);

    const Range& range() const { return range_; }
    double       value() const { return value_; }

    // The value as the field shows it, the one way: "1", "0.8", "1.125".
    std::string text() const { return textOf(value_); }

    // Where the handle is on the track, 0 (min, and under it) to 1 (max).
    double position() const;

    // The handle dragged to that place of the track (under 0 and over 1 are
    // the ends). True when the value changed.
    bool drag(double position);

    // A text given by the field. False when it is not a number: nothing
    // changes. True otherwise, the value changed or not.
    bool type(std::string_view typed);

    // A value from elsewhere (an image reused): taken into the range, on a
    // step or not. True when the value changed.
    bool set(double value);

    static std::string textOf(double value);

private:
    Range  range_;
    double value_ = 0.0;
};

}  // namespace slider
