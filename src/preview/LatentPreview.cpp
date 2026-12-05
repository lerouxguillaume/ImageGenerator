#include "LatentPreview.hpp"
#include <algorithm>
#include <cmath>

namespace preview {

namespace {

// Red, green and blue as a weighted sum of the four latent channels, plus a
// constant. The usual approximation of the VAE decoder by one linear layer;
// the values are those the other Stable Diffusion tools use for their own
// previews.
struct Mix {
    float weight[4][3];
    float bias[3];
};

constexpr Mix kSd15{{{0.3512f, 0.2297f, 0.3227f},
                     {0.3250f, 0.4974f, 0.2350f},
                     {-0.2829f, 0.1762f, 0.2721f},
                     {-0.2120f, -0.2616f, -0.7177f}},
                    {0.f, 0.f, 0.f}};

constexpr Mix kSdxl{{{0.3651f, 0.4232f, 0.4341f},
                     {-0.2533f, -0.0042f, 0.1068f},
                     {0.1076f, 0.1111f, -0.0362f},
                     {-0.3165f, -0.2492f, -0.2188f}},
                    {0.1084f, -0.0175f, -0.0011f}};

} // namespace

Frame toFrame(const std::vector<float>& latent, int w, int h, ModelType type) {
    if (w <= 0 || h <= 0) return {};
    const std::size_t plane = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
    if (latent.size() != plane * 4) return {};
    const Mix& mix = type == ModelType::SDXL ? kSdxl : kSd15;

    Frame frame;
    frame.w = w;
    frame.h = h;
    frame.rgba.resize(plane * 4);
    for (std::size_t i = 0; i < plane; ++i) {
        for (int c = 0; c < 3; ++c) {
            float v = mix.bias[c];
            for (int k = 0; k < 4; ++k) v += mix.weight[k][c] * latent[static_cast<std::size_t>(k) * plane + i];
            // [-1, 1] to [0, 255]; a value that is not a number shows as black.
            const float byte = std::isfinite(v) ? std::clamp((v + 1.f) * 127.5f, 0.f, 255.f) : 0.f;
            frame.rgba[i * 4 + static_cast<std::size_t>(c)] = static_cast<std::uint8_t>(std::lround(byte));
        }
        frame.rgba[i * 4 + 3] = 255;
    }
    return frame;
}

} // namespace preview
