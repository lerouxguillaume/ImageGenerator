#include "RegionPlan.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

namespace region {

namespace {

// An edge at less than this from the image's border is on it.
constexpr float kOnBorder = 1e-4f;

std::string number(float v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", static_cast<double>(v));
    return buf;
}

bool blankText(const std::string& s) {
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c) != 0; });
}

} // namespace

void check(const std::vector<Region>& regions, float base) {
    if (regions.empty()) return;
    if (static_cast<int>(regions.size()) > kMaxRegions)
        throw std::invalid_argument(std::to_string(regions.size()) + " regions given, "
                                    + std::to_string(kMaxRegions) + " at most");
    for (const Region& r : regions) {
        const bool finite = std::isfinite(r.x0) && std::isfinite(r.y0) && std::isfinite(r.x1) && std::isfinite(r.y1);
        if (!finite || r.x0 < 0.0f || r.y0 < 0.0f || r.x1 > 1.0f || r.y1 > 1.0f)
            throw std::invalid_argument("region " + describe(r) + ": the rectangle is in fractions of the image, 0 to 1");
        if (r.x1 - r.x0 < kMinSide || r.y1 - r.y0 < kMinSide)
            throw std::invalid_argument("region " + describe(r) + ": each side is at least " + number(kMinSide)
                                        + " of the image (left before right, top before bottom)");
        if (blankText(r.text))
            throw std::invalid_argument("region " + describe(r) + ": no text");
    }
    if (!std::isfinite(base) || base < 0.0f || base > kMaxBase)
        throw std::invalid_argument("regions: the weight of the main prompt alone is 0 to " + number(kMaxBase)
                                    + ", not " + number(base));
}

const Region* regionAt(const std::vector<Region>& regions, float x, float y) {
    const Region* found = nullptr;
    float foundArea = 0.0f;
    for (const Region& r : regions) {
        if (x < r.x0 || x > r.x1 || y < r.y0 || y > r.y1) continue;
        const float area = (r.x1 - r.x0) * (r.y1 - r.y0);
        if (!found || area < foundArea) { found = &r; foundArea = area; }
    }
    return found;
}

std::string textOf(const std::string& mainPrompt, const Region& region) {
    // The main prompt without the blanks and commas around it.
    const auto skipped = [](char c) { return c == ',' || std::isspace(static_cast<unsigned char>(c)) != 0; };
    std::size_t begin = 0, end = mainPrompt.size();
    while (begin < end && skipped(mainPrompt[begin])) ++begin;
    while (end > begin && skipped(mainPrompt[end - 1])) --end;
    if (begin == end) return region.text;
    return region.text + ", " + mainPrompt.substr(begin, end - begin);
}

int softCells(int latentW, int latentH) {
    return std::max(2, std::min(latentW, latentH) / 16);
}

Weights weights(const std::vector<Region>& regions, int latentW, int latentH, float base) {
    Weights out;
    const std::size_t cells = static_cast<std::size_t>(std::max(latentW, 0)) * static_cast<std::size_t>(std::max(latentH, 0));
    out.regions.assign(regions.size(), std::vector<float>(cells, 0.0f));
    out.rest.assign(cells, 0.0f);
    if (cells == 0) return out;

    const float soft = static_cast<float>(softCells(latentW, latentH));
    const float b    = std::clamp(base, 0.0f, kMaxBase);
    const float w    = static_cast<float>(latentW);
    const float h    = static_cast<float>(latentH);
    constexpr float kFar = std::numeric_limits<float>::infinity();

    std::vector<float> raw(regions.size());
    for (int y = 0; y < latentH; ++y) {
        for (int x = 0; x < latentW; ++x) {
            const float cx = static_cast<float>(x) + 0.5f;   // the cell's centre, in cells
            const float cy = static_cast<float>(y) + 0.5f;
            float sum = 0.0f;
            for (std::size_t i = 0; i < regions.size(); ++i) {
                const Region& r = regions[i];
                // How far inside the rectangle the cell is (negative: outside),
                // counting only the edges that are not the image's own.
                float inside = kFar;
                if (r.x0 > kOnBorder)        inside = std::min(inside, cx - r.x0 * w);
                if (r.x1 < 1.0f - kOnBorder) inside = std::min(inside, r.x1 * w - cx);
                if (r.y0 > kOnBorder)        inside = std::min(inside, cy - r.y0 * h);
                if (r.y1 < 1.0f - kOnBorder) inside = std::min(inside, r.y1 * h - cy);
                raw[i] = inside == kFar ? 1.0f : std::clamp(0.5f + inside / soft, 0.0f, 1.0f);
                sum += raw[i];
            }
            // The regions share what the base leaves; under a full cover the
            // rest goes to the main prompt too.
            const float scale = (1.0f - b) / std::max(sum, 1.0f);
            const std::size_t cell = static_cast<std::size_t>(y) * static_cast<std::size_t>(latentW)
                                   + static_cast<std::size_t>(x);
            float given = 0.0f;
            for (std::size_t i = 0; i < regions.size(); ++i) {
                out.regions[i][cell] = raw[i] * scale;
                given += raw[i] * scale;
            }
            const float rest = std::max(0.0f, 1.0f - given);
            // Rounding only: not a reason for one more UNet run per step.
            out.rest[cell] = rest < 1e-5f ? 0.0f : rest;
            if (out.rest[cell] > 0.0f) out.restUsed = true;
        }
    }
    return out;
}

float rounded(float v) {
    return static_cast<float>(std::round(static_cast<double>(v) * 10000.0) / 10000.0);
}

Region rounded(Region r) {
    r.x0 = rounded(r.x0);
    r.y0 = rounded(r.y0);
    r.x1 = rounded(r.x1);
    r.y1 = rounded(r.y1);
    return r;
}

std::string place(const Region& r) {
    const auto is = [&](float x0, float y0, float x1, float y1) {
        const auto same = [](float a, float b) { return std::fabs(a - b) < 0.005f; };
        return same(r.x0, x0) && same(r.y0, y0) && same(r.x1, x1) && same(r.y1, y1);
    };
    if (is(0.0f, 0.0f, 1.0f, 1.0f)) return "whole image";
    if (is(0.0f, 0.0f, 0.5f, 1.0f)) return "left half";
    if (is(0.5f, 0.0f, 1.0f, 1.0f)) return "right half";
    if (is(0.0f, 0.0f, 1.0f, 0.5f)) return "top half";
    if (is(0.0f, 0.5f, 1.0f, 1.0f)) return "bottom half";
    // The three columns of the REGIONS card.
    const float third = 1.0f / 3.0f;
    if (is(0.0f, 0.0f, third, 1.0f))         return "left third";
    if (is(third, 0.0f, 2.0f * third, 1.0f)) return "middle third";
    if (is(2.0f * third, 0.0f, 1.0f, 1.0f))  return "right third";
    const auto percent = [](float v) { return std::to_string(static_cast<int>(std::lround(v * 100.0f))); };
    return percent(r.x0) + " to " + percent(r.x1) + " % across, " + percent(r.y0) + " to " + percent(r.y1)
         + " % down";
}

// ── The layouts of the window ─────────────────────────────────────────────────

namespace {

// The rectangle of a part, without a text.
Region partRect(Layout layout, int part) {
    const float n = static_cast<float>(partCount(layout));
    const float a = rounded(static_cast<float>(part) / n);
    const float b = rounded(static_cast<float>(part + 1) / n);
    return layout == Layout::Rows2 ? Region{0.0f, a, 1.0f, b, {}} : Region{a, 0.0f, b, 1.0f, {}};
}

bool sameRect(const Region& a, const Region& b) {
    const auto same = [](float x, float y) { return std::fabs(x - y) < 0.005f; };
    return same(a.x0, b.x0) && same(a.y0, b.y0) && same(a.x1, b.x1) && same(a.y1, b.y1);
}

} // namespace

int partCount(Layout layout) { return layout == Layout::Columns3 ? 3 : 2; }

const char* layoutLabel(Layout layout) {
    switch (layout) {
        case Layout::Columns2: return "Left | Right";
        case Layout::Columns3: return "3 columns";
        case Layout::Rows2:    return "Top | Bottom";
    }
    return "";
}

const char* partLabel(Layout layout, int part) {
    switch (layout) {
        case Layout::Columns2: return part == 0 ? "Left" : "Right";
        case Layout::Columns3: return part == 0 ? "Left" : part == 1 ? "Middle" : "Right";
        case Layout::Rows2:    return part == 0 ? "Top" : "Bottom";
    }
    return "";
}

const char* layoutId(Layout layout) {
    switch (layout) {
        case Layout::Columns2: return "columns2";
        case Layout::Columns3: return "columns3";
        case Layout::Rows2:    return "rows2";
    }
    return "";
}

std::optional<Layout> layoutFromId(const std::string& id) {
    for (Layout layout : kLayouts)
        if (id == layoutId(layout)) return layout;
    return std::nullopt;
}

std::vector<Region> fromCard(const Card& card) {
    std::vector<Region> regions;
    for (int part = 0; part < partCount(card.layout); ++part) {
        const std::string& text = card.texts[static_cast<std::size_t>(part)];
        if (blankText(text)) continue;
        Region r = partRect(card.layout, part);
        r.text = text;
        regions.push_back(std::move(r));
    }
    return regions;
}

Card withLayout(Card card, Layout layout) {
    if (partCount(card.layout) != partCount(layout)) std::swap(card.texts[1], card.texts[2]);
    card.layout = layout;
    return card;
}

std::optional<Card> cardOf(const std::vector<Region>& regions) {
    if (regions.empty()) return std::nullopt;
    for (Layout layout : kLayouts) {
        Card card;
        card.layout = layout;
        std::array<bool, kMaxParts> taken{};
        bool fits = true;
        for (const Region& r : regions) {
            int found = -1;
            for (int part = 0; part < partCount(layout) && found < 0; ++part)
                if (!taken[static_cast<std::size_t>(part)] && sameRect(r, partRect(layout, part))) found = part;
            if (found < 0) { fits = false; break; }
            taken[static_cast<std::size_t>(found)] = true;
            card.texts[static_cast<std::size_t>(found)] = r.text;
        }
        if (fits) return card;
    }
    return std::nullopt;
}

std::string describe(const Region& r) {
    return "left " + number(r.x0) + " to " + number(r.x1) + ", top " + number(r.y0) + " to " + number(r.y1)
         + ": " + r.text;
}

} // namespace region
