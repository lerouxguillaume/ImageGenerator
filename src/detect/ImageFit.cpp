#include "ImageFit.hpp"

#include <algorithm>
#include <stdexcept>

namespace detect {

Letterbox letterbox(int imageW, int imageH, int inputW, int inputH) {
    if (imageW < 1 || imageH < 1 || inputW < 1 || inputH < 1)
        throw std::invalid_argument("letterbox: a size under 1");
    Letterbox fit;
    fit.ratio    = std::min(static_cast<float>(inputW) / static_cast<float>(imageW),
                            static_cast<float>(inputH) / static_cast<float>(imageH));
    fit.contentW = std::clamp(static_cast<int>(static_cast<float>(imageW) * fit.ratio), 1, inputW);
    fit.contentH = std::clamp(static_cast<int>(static_cast<float>(imageH) * fit.ratio), 1, inputH);
    return fit;
}

PixelBox toImage(const PixelBox& inInput, const Letterbox& fit, int imageW, int imageH) {
    const float w = static_cast<float>(imageW), h = static_cast<float>(imageH);
    PixelBox box;
    box.x0    = std::clamp(inInput.x0 / fit.ratio, 0.0f, w);
    box.y0    = std::clamp(inInput.y0 / fit.ratio, 0.0f, h);
    box.x1    = std::clamp(inInput.x1 / fit.ratio, 0.0f, w);
    box.y1    = std::clamp(inInput.y1 / fit.ratio, 0.0f, h);
    box.score = inInput.score;
    return box;
}

Crop personCrop(const PixelBox& box, int inputW, int inputH, float padding) {
    if (inputW < 1 || inputH < 1) throw std::invalid_argument("personCrop: an input size under 1");
    if (!(box.x1 > box.x0) || !(box.y1 > box.y0)) throw std::invalid_argument("personCrop: an empty box");
    float w = (box.x1 - box.x0) * padding;
    float h = (box.y1 - box.y0) * padding;
    const float shape = static_cast<float>(inputW) / static_cast<float>(inputH);
    if (w > h * shape) h = w / shape;
    else               w = h * shape;
    const float cx = (box.x0 + box.x1) / 2.0f;
    const float cy = (box.y0 + box.y1) / 2.0f;
    return {cx - w / 2.0f, cy - h / 2.0f, w, h};
}

PixelPoint toImage(const PixelPoint& inInput, const Crop& crop, int inputW, int inputH) {
    return {inInput.x * crop.width / static_cast<float>(inputW) + crop.left,
            inInput.y * crop.height / static_cast<float>(inputH) + crop.top,
            inInput.score};
}

} // namespace detect
