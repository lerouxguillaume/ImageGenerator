#include "SliderValue.hpp"

namespace window {

void SliderValue::setRange(slider::Range range) {
    asked_ = range;
    // The value asked for, not the one the range of before made of it: with
    // min 1, max 4 and value 2 set in that order, 2 must not become 1 for
    // having been read against the first range (0 to 1).
    value_ = slider::Value(asked_, askedValue_);
    emit changed();
}

void SliderValue::setMin(double min) {
    slider::Range range = asked_;
    range.min = min;
    setRange(range);
}

void SliderValue::setMax(double max) {
    slider::Range range = asked_;
    range.max = max;
    setRange(range);
}

void SliderValue::setStep(double step) {
    slider::Range range = asked_;
    range.step = step;
    setRange(range);
}

void SliderValue::setWhole(bool whole) {
    slider::Range range = asked_;
    range.whole = whole;
    setRange(range);
}

void SliderValue::setBelow(double below) {
    slider::Range range = asked_;
    range.below = below;
    setRange(range);
}

void SliderValue::setValue(double value) {
    askedValue_ = value;
    if (value_.set(value)) emit changed();
}

void SliderValue::drag(double position) {
    if (!value_.drag(position)) return;
    askedValue_ = value_.value();
    emit changed();
}

bool SliderValue::type(const QString& typed) {
    const double before = value_.value();
    if (!value_.type(typed.toStdString())) return false;
    askedValue_ = value_.value();
    if (value_.value() != before) emit changed();
    return true;
}

}  // namespace window
