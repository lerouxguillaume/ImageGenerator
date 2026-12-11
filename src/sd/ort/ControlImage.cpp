#include "ControlImage.hpp"
#include "../../failure/Failure.hpp"
#include "PoseDetector.hpp"
#include "DepthDetector.hpp"
#include "../../detect/DetectorCatalog.hpp"
#include "../../managers/Logger.hpp"
#include <algorithm>
#include <filesystem>
#include <cmath>
#include <stdexcept>
#include <type_traits>
#include <variant>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace sd {

namespace {

// std::visit with one lambda per alternative: a new alternative of ImageSpec
// that is not handled does not compile.
template <class... Fs> struct Overloaded : Fs... { using Fs::operator()...; };
template <class... Fs> Overloaded(Fs...) -> Overloaded<Fs...>;

detect::DetectorInfo detectorOf(const std::string& id, const ControlImageTools& tools) {
    if (id.empty())
        throw std::logic_error("makeControlImage: the spec names no detector (resolveControlSpec)");
    return detect::describe(std::filesystem::path(tools.detectorDir) / id).orThrow();
}

} // namespace

bool needsDetector(const controlnet::ImageSpec& spec) {
    return std::visit(Overloaded{
        [](const controlnet::AsGiven&)    { return false; },
        [](const controlnet::CannyEdges&) { return false; },
        [](const controlnet::PoseOf&)     { return true; },
        [](const controlnet::DepthOf&)    { return true; },
    }, spec);
}

Detected detectForControl(const cv::Mat& given, const controlnet::ImageSpec& spec,
                          const ControlImageTools& tools) {
    if (given.empty()) throw std::logic_error("makeControlImage: no image");
    return std::visit(Overloaded{
        [](const controlnet::AsGiven&)    -> Detected { return std::monostate{}; },
        [](const controlnet::CannyEdges&) -> Detected { return std::monostate{}; },
        [&](const controlnet::PoseOf& how) -> Detected {
            const detect::DetectorInfo detector = detectorOf(how.detector, tools);
            detect::Pose pose = detectPose(given, detector, tools.stopToken);
            if (tools.stopToken.stop_requested()) return std::monostate{};
            std::size_t seen = 0;
            for (const detect::Person& person : pose.people)
                for (const detect::Keypoint& joint : person.body) seen += detect::visible(joint) ? 1 : 0;
            if (seen == 0) throw failure::Error(failure::input(kNoPoseFound));
            Logger::info("ControlNet: pose of the image (" + detector.id + ", "
                         + std::to_string(pose.people.size()) + " person(s), " + std::to_string(seen)
                         + " body joints)");
            return pose;
        },
        [&](const controlnet::DepthOf& how) -> Detected {
            const detect::DetectorInfo detector = detectorOf(how.detector, tools);
            detect::DepthMap depth = detectDepth(given, detector, tools.stopToken);
            if (tools.stopToken.stop_requested() || depth.nearness.empty()) return std::monostate{};
            Logger::info("ControlNet: depth of the image (" + detector.id + ", "
                         + std::to_string(depth.width) + "x" + std::to_string(depth.height) + ")");
            return depth;
        },
    }, spec);
}

cv::Mat drawControlImage(const cv::Mat& given, const controlnet::ImageSpec& spec,
                         const Detected& detected, int w, int h) {
    if (given.empty() || w < 1 || h < 1)
        throw std::logic_error("makeControlImage: no image, or no size");
    // An image of another shape than the run keeps its shape: the control image
    // is made at the size it fits in and laid on black, which every kind of
    // ControlNet reads as nothing there (no line, no body, far away).
    const controlnet::Placement fit = controlnet::fitInside(given.cols, given.rows, w, h);
    const bool whole = fit.w == w && fit.h == h;
    cv::Mat made = std::visit(Overloaded{
        [&](const controlnet::AsGiven& how) -> cv::Mat {
            // For a depth ControlNet: the part of the image that has the run's
            // shape, in its own pixels, no bars.
            if (how.crop) {
                const controlnet::Placement part = controlnet::cropToShape(given.cols, given.rows, w, h);
                if (part.w == given.cols && part.h == given.rows) return given;
                return given(cv::Rect(part.x, part.y, part.w, part.h)).clone();
            }
            // Kept at its own size: the bars are added around it.
            const controlnet::Padding pad = controlnet::padToShape(given.cols, given.rows, w, h);
            if (pad.canvasW == given.cols && pad.canvasH == given.rows) return given;
            cv::Mat canvas = cv::Mat::zeros(pad.canvasH, pad.canvasW, given.type());
            given.copyTo(canvas(cv::Rect(pad.x, pad.y, given.cols, given.rows)));
            return canvas;
        },
        [&](const controlnet::CannyEdges& how) -> cv::Mat { return cannyEdges(given, fit.w, fit.h, how.low, how.high); },
        [&](const controlnet::PoseOf& how) -> cv::Mat {
            const auto* pose = std::get_if<detect::Pose>(&detected);
            if (pose == nullptr) throw std::logic_error("makeControlImage: no pose was detected for this image");
            detect::DrawOptions options;
            options.hands = how.hands;
            return drawPose(detect::layoutPose(*pose, fit.w, fit.h, options), fit.w, fit.h);
        },
        [&](const controlnet::DepthOf& how) -> cv::Mat {
            const auto* depth = std::get_if<detect::DepthMap>(&detected);
            if (depth == nullptr) throw std::logic_error("makeControlImage: no depth was estimated for this image");
            if (how.bars) return drawDepth(*depth, fit.w, fit.h);
            // The part of the map that has the run's shape, at the run's size:
            // no bars, which a depth ControlNet reads as far away and draws as
            // flat bands. The depth is that of the whole photo, cut afterwards.
            const controlnet::Placement part = controlnet::cropToShape(depth->width, depth->height, w, h);
            if (part.w == depth->width && part.h == depth->height) return drawDepth(*depth, w, h);
            detect::DepthMap cut;
            cut.width  = part.w;
            cut.height = part.h;
            cut.nearness.reserve(static_cast<std::size_t>(part.w) * static_cast<std::size_t>(part.h));
            for (int y = 0; y < part.h; ++y) {
                const auto row = depth->nearness.begin()
                    + static_cast<std::ptrdiff_t>(part.y + y) * depth->width + part.x;
                cut.nearness.insert(cut.nearness.end(), row, row + part.w);
            }
            return drawDepth(cut, w, h);
        },
    }, spec);
    if (whole || std::holds_alternative<controlnet::AsGiven>(spec)) return made;
    if (made.cols == w && made.rows == h) return made;   // depth: cut to the shape, no bars
    cv::Mat canvas = cv::Mat::zeros(h, w, made.type());
    made.copyTo(canvas(cv::Rect(fit.x, fit.y, fit.w, fit.h)));
    return canvas;
}

cv::Mat makeControlImage(const cv::Mat& given, const controlnet::ImageSpec& spec, int w, int h,
                         const ControlImageTools& tools) {
    if (given.empty() || w < 1 || h < 1)
        throw std::logic_error("makeControlImage: no image, or no size");
    const Detected detected = detectForControl(given, spec, tools);
    if (tools.stopToken.stop_requested()) return {};
    return drawControlImage(given, spec, detected, w, h);
}

controlnet::ImageSpec resolveControlSpec(const controlnet::ImageSpec& spec, const std::string& detectorDir) {
    // The task and the id asked for, when the spec runs a detector.
    const auto* pose  = std::get_if<controlnet::PoseOf>(&spec);
    const auto* depth = std::get_if<controlnet::DepthOf>(&spec);
    if (pose == nullptr && depth == nullptr) return spec;
    const detect::Task task  = pose ? detect::Task::Pose : detect::Task::Depth;
    const std::string& asked = pose ? pose->detector : depth->detector;
    const std::string  what  = pose ? "pose" : "depth";

    const detect::Catalog catalog = detect::scan(detectorDir);
    for (const detect::Rejected& r : catalog.rejected)
        Logger::warn("Detector not usable: " + r.reason);
    const detect::DetectorInfo* found = detect::select(catalog.detectors, task, asked);
    if (found == nullptr || (!asked.empty() && found->id != asked)) {
        for (const detect::Rejected& r : catalog.rejected)
            if (r.id == asked) throw failure::Error(failure::input("Detector not usable: " + r.reason));
        throw failure::Error(failure::input(asked.empty()
            ? "No " + what + " detector in " + detectorDir
            : "No " + what + " detector named " + asked + " in " + detectorDir));
    }
    if (pose) {
        controlnet::PoseOf resolved = *pose;
        resolved.detector = found->id;
        return resolved;
    }
    return controlnet::DepthOf{found->id, depth->bars};
}

cv::Mat drawPose(const detect::PoseDrawing& drawing, int w, int h) {
    if (w < 1 || h < 1) throw std::logic_error("drawPose: no size");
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
        throw std::logic_error("cannyEdges: no image, or no size");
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
