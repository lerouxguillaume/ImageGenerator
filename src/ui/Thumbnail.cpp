#include "Thumbnail.hpp"

#include <algorithm>
#include <cmath>

namespace ui {

namespace {

sf::Image resizeImage(const sf::Image& src, unsigned dstW, unsigned dstH) {
    sf::Image dst;
    dst.create(dstW, dstH);
    const unsigned srcW = src.getSize().x;
    const unsigned srcH = src.getSize().y;
    const float scaleX = static_cast<float>(srcW) / static_cast<float>(dstW);
    const float scaleY = static_cast<float>(srcH) / static_cast<float>(dstH);
    for (unsigned dy = 0; dy < dstH; ++dy) {
        for (unsigned dx = 0; dx < dstW; ++dx) {
            const float sx = (static_cast<float>(dx) + 0.5f) * scaleX - 0.5f;
            const float sy = (static_cast<float>(dy) + 0.5f) * scaleY - 0.5f;
            const int x0 = std::max(0, static_cast<int>(sx));
            const int y0 = std::max(0, static_cast<int>(sy));
            const int x1 = std::min(static_cast<int>(srcW) - 1, x0 + 1);
            const int y1 = std::min(static_cast<int>(srcH) - 1, y0 + 1);
            const float fx = sx - std::floor(sx);
            const float fy = sy - std::floor(sy);
            const auto c00 = src.getPixel(static_cast<unsigned>(x0), static_cast<unsigned>(y0));
            const auto c10 = src.getPixel(static_cast<unsigned>(x1), static_cast<unsigned>(y0));
            const auto c01 = src.getPixel(static_cast<unsigned>(x0), static_cast<unsigned>(y1));
            const auto c11 = src.getPixel(static_cast<unsigned>(x1), static_cast<unsigned>(y1));
            auto blerp = [&](sf::Uint8 a, sf::Uint8 b, sf::Uint8 c, sf::Uint8 d) -> sf::Uint8 {
                const float top = static_cast<float>(a) + fx * (static_cast<float>(b) - static_cast<float>(a));
                const float bot = static_cast<float>(c) + fx * (static_cast<float>(d) - static_cast<float>(c));
                return static_cast<sf::Uint8>(top + fy * (bot - top));
            };
            dst.setPixel(dx, dy, {blerp(c00.r,c10.r,c01.r,c11.r),
                                   blerp(c00.g,c10.g,c01.g,c11.g),
                                   blerp(c00.b,c10.b,c01.b,c11.b),
                                   blerp(c00.a,c10.a,c01.a,c11.a)});
        }
    }
    return dst;
}

} // namespace

sf::Image loadThumbnail(const std::string& path, unsigned side) {
    sf::Image img;
    if (!img.loadFromFile(path)) return {};
    const unsigned w = img.getSize().x;
    const unsigned h = img.getSize().y;
    if (w == 0 || h == 0 || side == 0) return {};
    const float scale = std::min(static_cast<float>(side) / static_cast<float>(w),
                                 static_cast<float>(side) / static_cast<float>(h));
    return resizeImage(img,
        std::max(1u, static_cast<unsigned>(static_cast<float>(w) * scale)),
        std::max(1u, static_cast<unsigned>(static_cast<float>(h) * scale)));
}

} // namespace ui
