#include "SliderValue.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdio>

namespace slider {
namespace {

// Six decimals: under what a field shows, over the noise of a sum of steps
// (0.05 * 3 is 0.15000000000000002).
double tidy(double value) { return std::round(value * 1e6) / 1e6; }

Range sound(Range range) {
    if (!(range.max > range.min)) range.max = range.min + 1.0;
    if (!(range.step > 0.0)) range.step = (range.max - range.min) / 100.0;
    if (!(range.below > 0.0)) range.below = 0.0;
    return range;
}

}  // namespace

Value::Value(Range range, double value) : range_(sound(range)) { set(value); }

double Value::position() const { return std::max(0.0, (value_ - range_.min) / (range_.max - range_.min)); }

bool Value::drag(double position) {
    position = std::clamp(position, 0.0, 1.0);
    const double asked = range_.min + position * (range_.max - range_.min);
    const double steps = std::round((asked - range_.min) / range_.step);
    double       taken = std::min(range_.min + steps * range_.step, range_.max);
    // The end is a place to stop at too, when the range is not a whole number
    // of steps: without this no drag would reach it.
    if (std::abs(range_.max - asked) < std::abs(taken - asked)) taken = range_.max;
    return set(taken);
}

bool Value::type(std::string_view typed) {
    const auto blank = [](char c) { return c == ' ' || c == '\t'; };
    while (!typed.empty() && blank(typed.front())) typed.remove_prefix(1);
    while (!typed.empty() && blank(typed.back())) typed.remove_suffix(1);
    if (!typed.empty() && typed.front() == '+') typed.remove_prefix(1);
    std::string text(typed);
    std::replace(text.begin(), text.end(), ',', '.');

    // from_chars reads the same on every system, whatever its language.
    double value = 0.0;
    const char* end = text.data() + text.size();
    const auto [stopped, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || stopped != end || !std::isfinite(value)) return false;
    set(value);
    return true;
}

bool Value::set(double value) {
    if (!std::isfinite(value)) return false;
    const double taken = tidy(std::clamp(range_.whole ? std::round(value) : value, range_.min - range_.below, range_.max));
    if (taken == value_) return false;
    value_ = taken;
    return true;
}

std::string Value::textOf(double value) {
    char text[32];
    std::snprintf(text, sizeof text, "%.6g", tidy(value));
    return text;
}

}  // namespace slider
