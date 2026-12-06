#include "InpaintMask.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

namespace inpaint {

namespace {

// One pass of a filter along the rows, then along the columns. `op` reduces the
// values of a window of 2 * radius + 1 cells (cut at the borders) to one.
template <class Op>
std::vector<float> separable(const std::vector<float>& in, int w, int h, int radius, Op op) {
    std::vector<float> tmp(in.size()), out(in.size());
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x) {
            const int a = std::max(0, x - radius), b = std::min(w - 1, x + radius);
            tmp[static_cast<std::size_t>(y) * w + x] =
                op(&in[static_cast<std::size_t>(y) * w + a], 1, b - a + 1);
        }
    for (int y = 0; y < h; ++y) {
        const int a = std::max(0, y - radius), b = std::min(h - 1, y + radius);
        for (int x = 0; x < w; ++x)
            out[static_cast<std::size_t>(y) * w + x] =
                op(&tmp[static_cast<std::size_t>(a) * w + x], w, b - a + 1);
    }
    return out;
}

float windowMax(const float* p, int stride, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; ++i) m = std::max(m, p[static_cast<std::ptrdiff_t>(i) * stride]);
    return m;
}

float windowMean(const float* p, int stride, int n) {
    float s = 0.0f;
    for (int i = 0; i < n; ++i) s += p[static_cast<std::ptrdiff_t>(i) * stride];
    return s / static_cast<float>(n);
}

} // namespace

int featherRadius(int w, int h) {
    return std::max(4, static_cast<int>(std::lround(std::min(w, h) / 64.0)));
}

int featherRadiusFor(int w, int h, int asked) {
    return asked < 0 ? featherRadius(w, h) : std::min(asked, kMaxFeather);
}

std::vector<float> fromGrey(const std::uint8_t* grey, int w, int h) {
    std::vector<float> mask(static_cast<std::size_t>(w) * h);
    for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = grey[i] > 127 ? 1.0f : 0.0f;
    return mask;
}

bool isEmpty(const std::vector<float>& mask) {
    return std::none_of(mask.begin(), mask.end(), [](float v) { return v > 0.0f; });
}

std::vector<float> feather(const std::vector<float>& mask, int w, int h, int radius) {
    if (radius <= 0 || mask.empty()) return mask;
    // Grown by half the radius, then averaged over the same half: the average
    // window of a painted pixel then lies entirely in the grown area (value 1),
    // and the fall to 0 happens outside what was painted, over `radius` pixels.
    const int half = std::max(1, (radius + 1) / 2);
    const int a    = std::max(1, half / 2);
    auto grown = separable(mask, w, h, half, windowMax);
    // Two short averages give a smoother ramp than one long one.
    auto soft = separable(grown, w, h, a, windowMean);
    soft      = separable(soft, w, h, half - a, windowMean);
    // Rounding in the sums must not leave the painted area a hair under 1, nor
    // the far outside a hair above 0.
    for (std::size_t i = 0; i < soft.size(); ++i) {
        if (mask[i] >= 1.0f || soft[i] > 0.999f) soft[i] = 1.0f;
        else if (soft[i] < 0.001f) soft[i] = 0.0f;
    }
    return soft;
}

std::vector<float> toLatent(const std::vector<float>& feathered, int w, int h) {
    const int lw = w / 8, lh = h / 8;
    std::vector<float> out(static_cast<std::size_t>(lw) * lh, 0.0f);
    for (int cy = 0; cy < lh; ++cy)
        for (int cx = 0; cx < lw; ++cx) {
            float sum = 0.0f;
            bool  painted = false;
            for (int y = cy * 8; y < cy * 8 + 8; ++y)
                for (int x = cx * 8; x < cx * 8 + 8; ++x) {
                    const float m = feathered[static_cast<std::size_t>(y) * w + x];
                    sum += m;
                    painted = painted || m >= 1.0f;
                }
            out[static_cast<std::size_t>(cy) * lw + cx] = painted ? 1.0f : sum / 64.0f;
        }
    return out;
}

void fillFromSurroundings(std::uint8_t* image, const std::vector<float>& mask,
                          int w, int h, int channels) {
    // The image at halved sizes, each level made of the known pixels of the
    // finer one only, until a level has no unknown pixel left; then back down,
    // each unknown pixel read from the level above (smoothly, between its
    // pixels). Far inside a large area the colour is an average of the whole
    // border, near the border it is the colour next to it.
    struct Level {
        int w = 0, h = 0;
        std::vector<float>        colour;   // w * h * channels
        std::vector<std::uint8_t> known;    // w * h
    };
    const auto ch = static_cast<std::size_t>(channels);
    std::vector<Level> levels(1);
    {
        Level& l = levels[0];
        l.w = w; l.h = h;
        l.colour.assign(static_cast<std::size_t>(w) * h * ch, 0.0f);
        l.known.assign(static_cast<std::size_t>(w) * h, 0);
        bool anyUnknown = false;
        for (std::size_t i = 0; i < l.known.size(); ++i) {
            if (mask[i] > 0.0f) { anyUnknown = true; continue; }
            l.known[i] = 1;
            for (std::size_t c = 0; c < ch; ++c) l.colour[i * ch + c] = static_cast<float>(image[i * ch + c]);
        }
        if (!anyUnknown) return;
    }
    const auto complete = [](const Level& l) {
        return std::all_of(l.known.begin(), l.known.end(), [](std::uint8_t k) { return k != 0; });
    };
    while (!complete(levels.back()) && (levels.back().w > 1 || levels.back().h > 1)) {
        const Level& fine = levels.back();
        Level coarse;
        coarse.w = (fine.w + 1) / 2;
        coarse.h = (fine.h + 1) / 2;
        coarse.colour.assign(static_cast<std::size_t>(coarse.w) * coarse.h * ch, 0.0f);
        coarse.known.assign(static_cast<std::size_t>(coarse.w) * coarse.h, 0);
        for (int y = 0; y < coarse.h; ++y)
            for (int x = 0; x < coarse.w; ++x) {
                const std::size_t o = static_cast<std::size_t>(y) * coarse.w + x;
                int n = 0;
                for (int fy = 2 * y; fy < std::min(2 * y + 2, fine.h); ++fy)
                    for (int fx = 2 * x; fx < std::min(2 * x + 2, fine.w); ++fx) {
                        const std::size_t i = static_cast<std::size_t>(fy) * fine.w + fx;
                        if (!fine.known[i]) continue;
                        ++n;
                        for (std::size_t c = 0; c < ch; ++c) coarse.colour[o * ch + c] += fine.colour[i * ch + c];
                    }
                if (n == 0) continue;
                coarse.known[o] = 1;
                for (std::size_t c = 0; c < ch; ++c) coarse.colour[o * ch + c] /= static_cast<float>(n);
            }
        levels.push_back(std::move(coarse));
    }
    {
        // Nothing known anywhere: mid-grey.
        Level& top = levels.back();
        for (std::size_t i = 0; i < top.known.size(); ++i)
            if (!top.known[i])
                for (std::size_t c = 0; c < ch; ++c) top.colour[i * ch + c] = 127.5f;
    }
    for (std::size_t li = levels.size() - 1; li-- > 0;) {
        Level&       fine   = levels[li];
        const Level& coarse = levels[li + 1];   // has a colour everywhere by now
        for (int y = 0; y < fine.h; ++y)
            for (int x = 0; x < fine.w; ++x) {
                const std::size_t i = static_cast<std::size_t>(y) * fine.w + x;
                if (fine.known[i]) continue;
                // The centre of this pixel in the coarse level's coordinates.
                const float cx = std::clamp((static_cast<float>(x) + 0.5f) / 2.0f - 0.5f,
                                            0.0f, static_cast<float>(coarse.w - 1));
                const float cy = std::clamp((static_cast<float>(y) + 0.5f) / 2.0f - 0.5f,
                                            0.0f, static_cast<float>(coarse.h - 1));
                const int   x0 = static_cast<int>(cx), y0 = static_cast<int>(cy);
                const int   x1 = std::min(x0 + 1, coarse.w - 1), y1 = std::min(y0 + 1, coarse.h - 1);
                const float tx = cx - static_cast<float>(x0), ty = cy - static_cast<float>(y0);
                const auto at = [&](int px, int py, std::size_t c) {
                    return coarse.colour[(static_cast<std::size_t>(py) * coarse.w + px) * ch + c];
                };
                for (std::size_t c = 0; c < ch; ++c)
                    fine.colour[i * ch + c] =
                          (1.0f - ty) * ((1.0f - tx) * at(x0, y0, c) + tx * at(x1, y0, c))
                        +         ty  * ((1.0f - tx) * at(x0, y1, c) + tx * at(x1, y1, c));
            }
    }
    const Level& full = levels[0];
    for (std::size_t i = 0; i < full.known.size(); ++i) {
        if (full.known[i]) continue;
        for (std::size_t c = 0; c < ch; ++c)
            image[i * ch + c] = static_cast<std::uint8_t>(
                std::lround(std::clamp(full.colour[i * ch + c], 0.0f, 255.0f)));
    }
}

void fillWithColour(std::uint8_t* image, const std::vector<float>& mask,
                    int w, int h, int channels, std::uint32_t colour) {
    const std::uint8_t bgr[3] = {static_cast<std::uint8_t>(colour & 0xFF),
                                 static_cast<std::uint8_t>((colour >> 8) & 0xFF),
                                 static_cast<std::uint8_t>((colour >> 16) & 0xFF)};
    const auto ch = static_cast<std::size_t>(channels);
    const std::size_t pixels = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < pixels; ++i) {
        if (mask[i] <= 0.0f) continue;
        for (std::size_t k = 0; k < std::min<std::size_t>(ch, 3); ++k)
            image[i * ch + k] = ch == 1 ? static_cast<std::uint8_t>((bgr[0] + bgr[1] + bgr[2]) / 3) : bgr[k];
    }
}

void fillWithNoise(std::uint8_t* image, const std::vector<float>& mask,
                   int w, int h, int channels) {
    // splitmix64: the same values on every platform, which a standard
    // distribution does not promise.
    std::uint64_t state = 0x9E3779B97F4A7C15ULL;
    auto next = [&state] {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    };
    const auto ch = static_cast<std::size_t>(channels);
    const std::size_t pixels = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < pixels; ++i) {
        if (mask[i] <= 0.0f) continue;
        const std::uint64_t r = next();
        for (std::size_t k = 0; k < std::min<std::size_t>(ch, 3); ++k)
            image[i * ch + k] = static_cast<std::uint8_t>((r >> (8 * k)) & 0xFF);
    }
}

const char* maskFillId(MaskFill fill) {
    switch (fill) {
        case MaskFill::Surroundings: return "surroundings";
        case MaskFill::Colour:       return "colour";
        case MaskFill::Noise:        return "noise";
        case MaskFill::Original:     break;
    }
    return "";
}

std::optional<MaskFill> maskFillFromId(std::string_view id) {
    if (id.empty())           return MaskFill::Original;
    if (id == "surroundings") return MaskFill::Surroundings;
    if (id == "colour")       return MaskFill::Colour;
    if (id == "noise")        return MaskFill::Noise;
    return std::nullopt;
}

std::optional<std::uint32_t> colourFromHex(std::string_view text) {
    if (!text.empty() && text.front() == '#') text.remove_prefix(1);
    if (text.size() != 6) return std::nullopt;
    std::uint32_t value = 0;
    for (char ch : text) {
        int digit = 0;
        if (ch >= '0' && ch <= '9')      digit = ch - '0';
        else if (ch >= 'a' && ch <= 'f') digit = ch - 'a' + 10;
        else if (ch >= 'A' && ch <= 'F') digit = ch - 'A' + 10;
        else return std::nullopt;
        value = value * 16 + static_cast<std::uint32_t>(digit);
    }
    return value;
}

std::string hexOfColour(std::uint32_t colour) {
    static constexpr char kDigits[] = "0123456789abcdef";
    std::string out(6, '0');
    for (int i = 0; i < 6; ++i) out[static_cast<std::size_t>(5 - i)] = kDigits[(colour >> (4 * i)) & 0xF];
    return out;
}

void keepOutside(std::vector<float>& x,
                 const std::vector<float>& source,
                 const std::vector<float>& noise,
                 float sigma,
                 const std::vector<float>& latentMask,
                 int channels,
                 float remaining) {
    const std::size_t plane = latentMask.size();
    for (int c = 0; c < channels; ++c)
        for (std::size_t i = 0; i < plane; ++i) {
            if (latentMask[i] > remaining) continue;   // free from here on
            const std::size_t j = static_cast<std::size_t>(c) * plane + i;
            x[j] = source[j] + noise[j] * sigma;
        }
}

void pasteBack(std::uint8_t* generated, const std::uint8_t* source,
               const std::vector<float>& feathered, int w, int h, int channels) {
    const std::size_t pixels = static_cast<std::size_t>(w) * h;
    for (std::size_t i = 0; i < pixels; ++i) {
        const float m = feathered[i];
        if (m >= 1.0f) continue;
        for (int c = 0; c < channels; ++c) {
            const std::size_t j = i * static_cast<std::size_t>(channels) + c;
            generated[j] = m <= 0.0f
                ? source[j]
                : static_cast<std::uint8_t>(std::lround(m * static_cast<float>(generated[j])
                                                        + (1.0f - m) * static_cast<float>(source[j])));
        }
    }
}

} // namespace inpaint
