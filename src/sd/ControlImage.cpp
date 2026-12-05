#include "ControlImage.hpp"
#include <algorithm>
#include <cmath>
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

cv::Mat drawPose(const detect::PoseDrawing& drawing, int w, int h) {
    if (w < 1 || h < 1) throw std::runtime_error("drawPose: no size");
    cv::Mat canvas(h, w, CV_8UC3, cv::Scalar(0, 0, 0));
    const auto bgr   = [](detect::Rgb c) { return cv::Scalar(c.b, c.g, c.r); };
    const auto point = [](float x, float y) { return cv::Point(cvRound(x), cvRound(y)); };
    const auto dots  = [&](const std::vector<detect::Dot>& list) {
        for (const detect::Dot& d : list)
            cv::circle(canvas, point(d.x, d.y), std::max(1, cvRound(d.radius)), bgr(d.color), cv::FILLED, cv::LINE_AA);
    };

    for (const detect::Limb& limb : drawing.limbs) {
        const double dx = limb.x1 - limb.x0, dy = limb.y1 - limb.y0;
        const double angle = std::atan2(dy, dx) * 180.0 / CV_PI;
        std::vector<cv::Point> outline;
        cv::ellipse2Poly(point((limb.x0 + limb.x1) / 2.0f, (limb.y0 + limb.y1) / 2.0f),
                         cv::Size(cvRound(std::hypot(dx, dy) / 2.0), std::max(1, cvRound(limb.halfWidth))),
                         cvRound(angle), 0, 360, 1, outline);
        cv::fillConvexPoly(canvas, outline, bgr(limb.color), cv::LINE_AA);
    }
    dots(drawing.joints);
    for (const detect::Line& line : drawing.handLines)
        cv::line(canvas, point(line.x0, line.y0), point(line.x1, line.y1), bgr(line.color),
                 std::max(1, cvRound(line.width)), cv::LINE_AA);
    dots(drawing.handDots);
    dots(drawing.faceDots);
    return canvas;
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
