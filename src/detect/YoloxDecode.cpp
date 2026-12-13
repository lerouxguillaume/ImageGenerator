#include "YoloxDecode.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace detect {

namespace {

// The +1 is the pixel-inclusive convention of the reference implementation
// (a box from pixel 3 to pixel 5 is 3 pixels wide).
float area(const PixelBox& b) { return (b.x1 - b.x0 + 1.0f) * (b.y1 - b.y0 + 1.0f); }

float overlap(const PixelBox& a, const PixelBox& b) {
    const float w = std::max(0.0f, std::min(a.x1, b.x1) - std::max(a.x0, b.x0) + 1.0f);
    const float h = std::max(0.0f, std::min(a.y1, b.y1) - std::max(a.y0, b.y0) + 1.0f);
    const float inter = w * h;
    return inter / (area(a) + area(b) - inter);
}

} // namespace

std::vector<PixelBox> nonMaxSuppression(std::vector<PixelBox> boxes, float threshold) {
    std::stable_sort(boxes.begin(), boxes.end(),
                     [](const PixelBox& a, const PixelBox& b) { return a.score > b.score; });
    std::vector<PixelBox> kept;
    for (const PixelBox& candidate : boxes) {
        const bool covered = std::any_of(kept.begin(), kept.end(), [&](const PixelBox& k) {
            return overlap(k, candidate) > threshold;
        });
        if (!covered) kept.push_back(candidate);
    }
    return kept;
}

failure::Result<std::vector<PixelBox>> decodeYolox(const float* output, std::size_t rows, std::size_t cols,
                                  int inputW, int inputH, const YoloxParams& params) {
    constexpr std::array<int, 3> kStrides{8, 16, 32};
    constexpr std::size_t kBoxFields = 5;   // x, y, w, h, objectness
    if (output == nullptr || inputW < 32 || inputH < 32)
        throw std::logic_error("YOLOX: no output, or an input under 32 pixels");
    std::size_t expected = 0;
    for (const int s : kStrides) expected += static_cast<std::size_t>(inputW / s) * static_cast<std::size_t>(inputH / s);
    if (rows != expected)
        return failure::input("YOLOX: " + std::to_string(rows) + " rows for an input of "
                              + std::to_string(inputW) + "x" + std::to_string(inputH)
                              + " (expected " + std::to_string(expected) + ")");
    if (params.classIndex < 0 || cols < kBoxFields + static_cast<std::size_t>(params.classIndex) + 1)
        return failure::input("YOLOX: " + std::to_string(cols) + " values per row, no class "
                              + std::to_string(params.classIndex));

    std::vector<PixelBox> candidates;
    std::size_t row = 0;
    for (const int stride : kStrides) {
        const int gridW = inputW / stride, gridH = inputH / stride;
        for (int gy = 0; gy < gridH; ++gy) {
            for (int gx = 0; gx < gridW; ++gx, ++row) {
                const float* v = output + row * cols;
                const float score = v[4] * v[kBoxFields + static_cast<std::size_t>(params.classIndex)];
                if (!(score > params.candidateMin)) continue;
                const float cx = (v[0] + static_cast<float>(gx)) * static_cast<float>(stride);
                const float cy = (v[1] + static_cast<float>(gy)) * static_cast<float>(stride);
                const float w  = std::exp(v[2]) * static_cast<float>(stride);
                const float h  = std::exp(v[3]) * static_cast<float>(stride);
                candidates.push_back({cx - w / 2.0f, cy - h / 2.0f, cx + w / 2.0f, cy + h / 2.0f, score});
            }
        }
    }
    std::vector<PixelBox> kept = nonMaxSuppression(std::move(candidates), params.nms);
    std::erase_if(kept, [&](const PixelBox& b) { return !(b.score > params.scoreMin); });
    return kept;
}

} // namespace detect
