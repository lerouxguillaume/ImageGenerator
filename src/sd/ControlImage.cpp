#include "ControlImage.hpp"
#include <algorithm>
#include <stdexcept>
#include <type_traits>
#include <variant>

namespace sd {

cv::Mat makeControlImage(const cv::Mat& given, const controlnet::ImageSpec& spec, int w, int h) {
    if (given.empty() || w < 1 || h < 1)
        throw std::runtime_error("makeControlImage: no image, or no size");
    return std::visit([&](const auto& how) -> cv::Mat {
        using How = std::decay_t<decltype(how)>;
        if constexpr (std::is_same_v<How, controlnet::AsGiven>) {
            return given;
        } else {
            // A new alternative of ImageSpec has to be handled here.
            static_assert(std::is_same_v<How, controlnet::CannyEdges>);
            return cannyEdges(given, w, h, how.low, how.high);
        }
    }, spec);
}

cv::Mat cannyEdges(const cv::Mat& bgr, int w, int h, int low, int high) {
    if (bgr.empty() || w < 1 || h < 1)
        throw std::runtime_error("cannyEdges: no image, or no size");
    cv::Mat colour;
    if (bgr.channels() == 1)      cv::cvtColor(bgr, colour, cv::COLOR_GRAY2BGR);
    else if (bgr.channels() == 4) cv::cvtColor(bgr, colour, cv::COLOR_BGRA2BGR);
    else                          colour = bgr;

    cv::Mat sized;
    if (colour.cols == w && colour.rows == h)
        sized = colour;
    else
        cv::resize(colour, sized, {w, h}, 0, 0,
                   colour.cols > w || colour.rows > h ? cv::INTER_AREA : cv::INTER_CUBIC);

    low  = std::clamp(low, 0, 255);
    high = std::clamp(high, low, 255);
    // On the three channels at once: an edge in any of them counts.
    cv::Mat edges;
    cv::Canny(sized, edges, low, high);
    cv::Mat out;
    cv::cvtColor(edges, out, cv::COLOR_GRAY2BGR);
    return out;
}

} // namespace sd
