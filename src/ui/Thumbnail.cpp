#include "Thumbnail.hpp"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace ui {

namespace {

// A reduction averages every pixel of the source under each pixel of the result
// (INTER_AREA): four neighbours per pixel, as an enlargement takes, leave most of
// a 1024 px image unread at 92 px and its fine detail grainy.
sf::Image resizeImage(const sf::Image& src, unsigned dstW, unsigned dstH) {
    const int srcW = static_cast<int>(src.getSize().x);
    const int srcH = static_cast<int>(src.getSize().y);
    // The image's own RGBA bytes, read only.
    const cv::Mat from(srcH, srcW, CV_8UC4, const_cast<sf::Uint8*>(src.getPixelsPtr()));
    const bool smaller = dstW < src.getSize().x || dstH < src.getSize().y;
    cv::Mat to;
    cv::resize(from, to, {static_cast<int>(dstW), static_cast<int>(dstH)}, 0, 0,
               smaller ? cv::INTER_AREA : cv::INTER_LINEAR);
    sf::Image dst;
    dst.create(dstW, dstH, to.data);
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
