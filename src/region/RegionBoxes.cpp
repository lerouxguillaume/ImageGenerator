#include "RegionBoxes.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>

namespace region {

namespace {

using Hold = Boxes::Hold;

bool holdsLeft(Hold h) { return h == Hold::Left || h == Hold::TopLeft || h == Hold::BottomLeft; }
bool holdsRight(Hold h) { return h == Hold::Right || h == Hold::TopRight || h == Hold::BottomRight; }
bool holdsTop(Hold h) { return h == Hold::Top || h == Hold::TopLeft || h == Hold::TopRight; }
bool holdsBottom(Hold h) { return h == Hold::Bottom || h == Hold::BottomLeft || h == Hold::BottomRight; }

// Nothing to say: the text encoder would be given no word.
bool saysNothing(const std::string& text) {
    return std::all_of(text.begin(), text.end(),
                       [](unsigned char c) { return c == ',' || std::isspace(c) != 0; });
}

float snapped(float v) { return v < kSnap ? 0.0f : v > 1.0f - kSnap ? 1.0f : v; }

Hold gripOf(const Region& r, float x, float y, float nearX, float nearY) {
    if (x < r.x0 - nearX || x > r.x1 + nearX || y < r.y0 - nearY || y > r.y1 + nearY) return Hold::Nothing;
    // Of two edges as near, the nearer one: a small box has both.
    const bool left   = std::fabs(x - r.x0) <= nearX && std::fabs(x - r.x0) <= std::fabs(x - r.x1);
    const bool right  = !left && std::fabs(x - r.x1) <= nearX;
    const bool top    = std::fabs(y - r.y0) <= nearY && std::fabs(y - r.y0) <= std::fabs(y - r.y1);
    const bool bottom = !top && std::fabs(y - r.y1) <= nearY;
    if (top) return left ? Hold::TopLeft : right ? Hold::TopRight : Hold::Top;
    if (bottom) return left ? Hold::BottomLeft : right ? Hold::BottomRight : Hold::Bottom;
    return left ? Hold::Left : right ? Hold::Right : Hold::Nothing;
}

}  // namespace

bool Boxes::select(int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= boxes_.size()) return false;
    selected_ = index;
    return true;
}

bool Boxes::remove(int index) {
    if (index < 0 || static_cast<std::size_t>(index) >= boxes_.size()) return false;
    boxes_.erase(boxes_.begin() + index);
    selected_ = -1;
    hold_     = Hold::Nothing;
    drawing_ = drawn_ = false;
    return true;
}

void Boxes::clear() { *this = Boxes{}; }

void Boxes::put(std::vector<Region> boxes) {
    clear();
    boxes_ = std::move(boxes);
    if (boxes_.size() > static_cast<std::size_t>(kMaxRegions)) boxes_.resize(static_cast<std::size_t>(kMaxRegions));
}

bool Boxes::setText(int index, const std::string& text) {
    if (index < 0 || static_cast<std::size_t>(index) >= boxes_.size()) return false;
    boxes_[static_cast<std::size_t>(index)].text = text;
    return true;
}

void Boxes::setLayout(Layout layout) {
    const std::optional<Card> now = cardOf(boxes_);
    if (now && now->layout == card_.layout) {
        for (int part = 0; part < partCount(card_.layout); ++part)
            card_.texts[static_cast<std::size_t>(part)] = now->texts[static_cast<std::size_t>(part)];
        card_ = withLayout(card_, layout);
    } else {
        card_ = {.layout = layout, .texts = {}};
        for (std::size_t i = 0; i < boxes_.size() && i < card_.texts.size(); ++i) card_.texts[i] = boxes_[i].text;
    }
    boxes_.clear();
    for (int part = 0; part < partCount(layout); ++part) {
        Region box = partRect(layout, part);
        box.text   = card_.texts[static_cast<std::size_t>(part)];
        boxes_.push_back(std::move(box));
    }
    selected_ = 0;
    hold_     = Hold::Nothing;
    drawing_ = drawn_ = false;
}

Hold Boxes::holdAt(float x, float y, float nearX, float nearY) const {
    if (selected_ >= 0) {
        const Hold grip = gripOf(boxes_[static_cast<std::size_t>(selected_)], x, y, nearX, nearY);
        if (grip != Hold::Nothing) return grip;
    }
    return regionAt(boxes_, x, y) ? Hold::Inside : Hold::Nothing;
}

void Boxes::press(float x, float y, float nearX, float nearY) {
    hold_    = holdAt(x, y, nearX, nearY);
    fromX_   = std::clamp(x, 0.0f, 1.0f);
    fromY_   = std::clamp(y, 0.0f, 1.0f);
    drawn_   = false;
    drawing_ = hold_ == Hold::Nothing && !full();
    if (hold_ == Hold::Inside) selected_ = static_cast<int>(regionAt(boxes_, x, y) - boxes_.data());
    if (hold_ == Hold::Nothing) selected_ = -1;
    else before_ = *held();
}

bool Boxes::dragTo(float x, float y) {
    x = std::clamp(x, 0.0f, 1.0f);
    y = std::clamp(y, 0.0f, 1.0f);
    if (drawing_) {
        if (std::fabs(x - fromX_) < kMinBoxSide || std::fabs(y - fromY_) < kMinBoxSide) {
            if (!drawn_) return false;
            // It does not go away again under the mouse: it stays as small as a
            // box can be, on the side the mouse is.
            const auto atLeast = [](float from, float to) {
                if (std::fabs(to - from) >= kMinBoxSide) return to;
                const float way = to < from ? -kMinBoxSide : kMinBoxSide;
                return from + way < 0.0f || from + way > 1.0f ? from - way : from + way;
            };
            x = atLeast(fromX_, x);
            y = atLeast(fromY_, y);
        }
        if (!drawn_) {
            boxes_.emplace_back();
            selected_ = static_cast<int>(boxes_.size()) - 1;
            drawn_    = true;
        }
        Region& box = *held();
        box.x0 = snapped(std::min(fromX_, x));
        box.x1 = snapped(std::max(fromX_, x));
        box.y0 = snapped(std::min(fromY_, y));
        box.y1 = snapped(std::max(fromY_, y));
        box    = rounded(box);
        return true;
    }
    if (hold_ == Hold::Nothing || !held()) return false;
    const float dx  = x - fromX_;
    const float dy  = y - fromY_;
    Region      box = before_;
    box.text        = held()->text;
    if (hold_ == Hold::Inside) {
        // Its size stays, whole inside the image.
        const float w = before_.x1 - before_.x0;
        const float h = before_.y1 - before_.y0;
        const auto  placed = [](float at, float side) {
            at = std::clamp(at, 0.0f, 1.0f - side);
            return at < kSnap ? 0.0f : at > 1.0f - side - kSnap ? 1.0f - side : at;
        };
        box.x0 = placed(before_.x0 + dx, w);
        box.y0 = placed(before_.y0 + dy, h);
        box.x1 = std::min(box.x0 + w, 1.0f);
        box.y1 = std::min(box.y0 + h, 1.0f);
    } else {
        if (holdsLeft(hold_)) box.x0 = std::clamp(snapped(before_.x0 + dx), 0.0f, before_.x1 - kMinBoxSide);
        if (holdsRight(hold_)) box.x1 = std::clamp(snapped(before_.x1 + dx), before_.x0 + kMinBoxSide, 1.0f);
        if (holdsTop(hold_)) box.y0 = std::clamp(snapped(before_.y0 + dy), 0.0f, before_.y1 - kMinBoxSide);
        if (holdsBottom(hold_)) box.y1 = std::clamp(snapped(before_.y1 + dy), before_.y0 + kMinBoxSide, 1.0f);
    }
    box = rounded(box);
    if (box == *held()) return false;
    *held() = box;
    return true;
}

bool Boxes::release() {
    const bool isNew = drawn_;
    hold_            = Hold::Nothing;
    drawing_ = drawn_ = false;
    return isNew;
}

std::string Boxes::whyNotRun() const {
    const bool waits = std::any_of(boxes_.begin(), boxes_.end(), [](const Region& r) { return saysNothing(r.text); });
    return waits ? "Write a text for each box first." : "";
}

std::string Boxes::costNote(bool guided) const {
    if (boxes_.empty()) return {};
    // The weights of any size say whether a cell is left to the prompt alone.
    const bool  rest   = weights(boxes_, 64, 64, 0.0f).restUsed;
    const int   others = guided ? 1 : 0;
    const float times  = static_cast<float>(static_cast<int>(boxes_.size()) + (rest ? 1 : 0) + others)
                         / static_cast<float>(1 + others);
    if (times <= 1.0f) return {};
    char text[48];
    std::snprintf(text, sizeof text, "About %g times as long", static_cast<double>(times));
    return text;
}

}  // namespace region
