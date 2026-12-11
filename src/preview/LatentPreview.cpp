#include "LatentPreview.hpp"
#include "../family/ModelFamily.hpp"
#include <algorithm>
#include <cmath>

namespace preview {

Frame toFrame(const std::vector<float>& latent, int w, int h, ModelType type) {
    if (w <= 0 || h <= 0) return {};
    const std::size_t plane = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (latent.size() != plane * 4) return {};
    const ModelFamily& family = modelfamily::of(type);

    Frame frame;
    frame.w = w;
    frame.h = h;
    frame.rgba.resize(plane * 4);
    for (std::size_t i = 0; i < plane; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = family.previewBias[c];
            for (int k = 0; k < 4; ++k) v += family.previewWeight[k][c] * latent[static_cast<std::size_t>(k) * plane + i];
            // [-1, 1] to [0, 255]; a value that is not a number shows as black.
            const float byte = std::isfinite(v) ? std::clamp((v + 1.f) * 127.5f, 0.f, 255.f) : 0.f;
            frame.rgba[i * 4 + static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(std::lround(byte));
        }
        frame.rgba[i * 4 + 3] = 255;
    }
    return frame;
}

} // namespace preview
