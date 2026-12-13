#include "DetailPlan.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>

namespace detail {

namespace {

// How far a region goes beyond the box of its points, as fractions of that
// box's width (left, right) and height (up, down). A face's points run from the
// eyebrows to the chin and from one side of the jaw to the other: the forehead
// and the hairline are above them.
struct Margins {
    float left, up, right, down;
};
constexpr Margins kFaceMargins{0.20f, 0.45f, 0.20f, 0.15f};
constexpr Margins kHandMargins{0.30f, 0.30f, 0.30f, 0.30f};

// The box of the points seen, enlarged and kept inside the image; nullopt when
// too few are seen or the box is too small.
template <std::size_t N>
std::optional<detect::PixelBox> boxOf(const std::array<detect::Keypoint, N>& points, int minSeen,
                                      const Margins& margins, int imageW, int imageH) {
    float x0 = 0.0f, y0 = 0.0f, x1 = 0.0f, y1 = 0.0f, score = 0.0f;
    int   seen = 0;
    for (const detect::Keypoint& k : points) {
        if (!detect::visible(k)) continue;
        const float x = k.x * static_cast<float>(imageW);
        const float y = k.y * static_cast<float>(imageH);
        if (seen == 0) { x0 = x1 = x; y0 = y1 = y; }
        x0 = std::min(x0, x); x1 = std::max(x1, x);
        y0 = std::min(y0, y); y1 = std::max(y1, y);
        score += k.score;
        ++seen;
    }
    if (seen < minSeen) return std::nullopt;

    const float w = x1 - x0, h = y1 - y0;
    detect::PixelBox box;
    box.x0    = std::clamp(x0 - margins.left  * w, 0.0f, static_cast<float>(imageW));
    box.x1    = std::clamp(x1 + margins.right * w, 0.0f, static_cast<float>(imageW));
    box.y0    = std::clamp(y0 - margins.up    * h, 0.0f, static_cast<float>(imageH));
    box.y1    = std::clamp(y1 + margins.down  * h, 0.0f, static_cast<float>(imageH));
    box.score = score / static_cast<float>(seen);
    if (box.x1 - box.x0 < kMinSide || box.y1 - box.y0 < kMinSide) return std::nullopt;
    return box;
}

float areaOf(const detect::PixelBox& b) { return (b.x1 - b.x0) * (b.y1 - b.y0); }

// How much two boxes overlap: intersection over union.
float overlap(const detect::PixelBox& a, const detect::PixelBox& b) {
    const float w = std::min(a.x1, b.x1) - std::max(a.x0, b.x0);
    const float h = std::min(a.y1, b.y1) - std::max(a.y0, b.y0);
    if (w <= 0.0f || h <= 0.0f) return 0.0f;
    const float inter = w * h;
    return inter / (areaOf(a) + areaOf(b) - inter);
}

// The largest first; among those of one kind only. Stable: equal sizes keep
// the order of the people.
void largestFirst(std::vector<Region>& regions) {
    std::stable_sort(regions.begin(), regions.end(), [](const Region& a, const Region& b) {
        return areaOf(a.box) > areaOf(b.box);
    });
}

} // namespace

const char* kindName(Kind kind) {
    return kind == Kind::Hand ? "hand" : "face";
}

std::vector<Region> regionsOf(const detect::Pose& pose, int imageW, int imageH, const Options& options) {
    std::vector<Region> regions;
    if (imageW < 1 || imageH < 1) return regions;
    if (options.faces) {
        for (const detect::Person& person : pose.people)
            if (const auto box = boxOf(person.face, kMinFacePoints, kFaceMargins, imageW, imageH))
                regions.push_back({Kind::Face, *box});
        largestFirst(regions);
    }
    if (options.hands) {
        std::vector<Region> hands;
        for (const detect::Person& person : pose.people) {
            if (const auto box = boxOf(person.leftHand, kMinHandPoints, kHandMargins, imageW, imageH))
                hands.push_back({Kind::Hand, *box});
            if (const auto box = boxOf(person.rightHand, kMinHandPoints, kHandMargins, imageW, imageH))
                hands.push_back({Kind::Hand, *box});
        }
        // The detector can put both hands of a person on the same one: of two
        // boxes that overlap that much, the better seen is the hand.
        std::stable_sort(hands.begin(), hands.end(), [](const Region& a, const Region& b) {
            return a.box.score > b.box.score;
        });
        std::vector<Region> kept;
        for (const Region& hand : hands) {
            const bool again = std::any_of(kept.begin(), kept.end(), [&](const Region& k) {
                return overlap(k.box, hand.box) > kSameHandOverlap;
            });
            if (!again) kept.push_back(hand);
        }
        largestFirst(kept);
        regions.insert(regions.end(), kept.begin(), kept.end());
    }
    return regions;
}

Area areaAround(const detect::PixelBox& box, int imageW, int imageH, int runW, int runH, float context) {
    const float boxW = box.x1 - box.x0, boxH = box.y1 - box.y0;
    if (!(boxW > 0.0f) || !(boxH > 0.0f)) throw std::logic_error("detail: empty box");
    if (imageW < 1 || imageH < 1 || runW < 1 || runH < 1)
        throw std::logic_error("detail: size under 1");

    // The shape of the run, large enough for the box and what is around it.
    const float shape = static_cast<float>(runW) / static_cast<float>(runH);   // width per height
    float w = std::max(boxW * context, boxH * context * shape);
    // The largest area of that shape the image holds.
    w = std::min({w, static_cast<float>(imageW), static_cast<float>(imageH) * shape});

    Area area;
    area.width  = std::clamp(static_cast<int>(std::lround(w)), 1, imageW);
    area.height = std::clamp(static_cast<int>(std::lround(static_cast<float>(area.width) / shape)), 1, imageH);
    const float cx = (box.x0 + box.x1) / 2.0f, cy = (box.y0 + box.y1) / 2.0f;
    area.left = std::clamp(static_cast<int>(std::lround(cx - static_cast<float>(area.width) / 2.0f)),
                           0, imageW - area.width);
    area.top  = std::clamp(static_cast<int>(std::lround(cy - static_cast<float>(area.height) / 2.0f)),
                           0, imageH - area.height);
    return area;
}

bool gains(const Area& area, int runW, int runH) {
    if (area.width < 1 || area.height < 1) return false;
    return static_cast<float>(runW) >= kMinGain * static_cast<float>(area.width)
        && static_cast<float>(runH) >= kMinGain * static_cast<float>(area.height);
}

std::vector<std::uint8_t> areaMask(const detect::PixelBox& box, const Area& area, int w, int h) {
    std::vector<std::uint8_t> mask(static_cast<std::size_t>(std::max(w, 0)) * static_cast<std::size_t>(std::max(h, 0)), 0);
    if (w < 1 || h < 1 || area.width < 1 || area.height < 1) return mask;
    // The box in pixels of the mask.
    const float sx = static_cast<float>(w) / static_cast<float>(area.width);
    const float sy = static_cast<float>(h) / static_cast<float>(area.height);
    const float cx = ((box.x0 + box.x1) / 2.0f - static_cast<float>(area.left)) * sx;
    const float cy = ((box.y0 + box.y1) / 2.0f - static_cast<float>(area.top)) * sy;
    const float rx = (box.x1 - box.x0) / 2.0f * sx;
    const float ry = (box.y1 - box.y0) / 2.0f * sy;
    if (!(rx > 0.0f) || !(ry > 0.0f)) return mask;
    for (int y = 0; y < h; ++y) {
        const float dy = (static_cast<float>(y) + 0.5f - cy) / ry;
        for (int x = 0; x < w; ++x) {
            const float dx = (static_cast<float>(x) + 0.5f - cx) / rx;
            if (dx * dx + dy * dy <= 1.0f) mask[static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)] = 255;
        }
    }
    return mask;
}

} // namespace detail
