#include "ControlImageSpec.hpp"

#include <cmath>
#include <algorithm>
#include <cctype>
#include <type_traits>

namespace controlnet {

namespace {

// std::visit with one lambda per alternative: a new alternative that is not
// handled does not compile.
template <class... Fs> struct Overloaded : Fs... { using Fs::operator()...; };
template <class... Fs> Overloaded(Fs...) -> Overloaded<Fs...>;

} // namespace

std::string recordName(const ImageSpec& spec) {
    return std::visit(Overloaded{
        [](const AsGiven&)    { return std::string(); },
        [](const CannyEdges&) { return std::string("canny"); },
        [](const PoseOf&)     { return std::string("pose"); },
        [](const DepthOf&)    { return std::string("depth"); },
    }, spec);
}

std::string sourcePhrase(const ImageSpec& spec) {
    return std::visit(Overloaded{
        [](const AsGiven&)    { return std::string(); },
        [](const CannyEdges&) { return std::string("edges of "); },
        [](const PoseOf&)     { return std::string("pose of "); },
        [](const DepthOf&)    { return std::string("depth of "); },
    }, spec);
}

std::string detectorOf(const ImageSpec& spec) {
    return std::visit(Overloaded{
        [](const AsGiven&)        { return std::string(); },
        [](const CannyEdges&)     { return std::string(); },
        [](const PoseOf& pose)    { return pose.detector; },
        [](const DepthOf& depth)  { return depth.detector; },
    }, spec);
}

ImageSpec withDefaults(const ImageSpec& spec) {
    return std::visit(Overloaded{
        [](const AsGiven& given) -> ImageSpec { return given; },
        [](const CannyEdges& canny) -> ImageSpec {
            return CannyEdges{canny.low > 0 ? canny.low : kCannyLow,
                              canny.high > 0 ? canny.high : kCannyHigh};
        },
        [](const PoseOf& pose) -> ImageSpec { return pose; },
        [](const DepthOf& depth) -> ImageSpec { return depth; },
    }, spec);
}

const char* methodName(ImageMethod method) {
    switch (method) {
        case ImageMethod::AsGiven: return "none";
        case ImageMethod::Canny:   return "canny";
        case ImageMethod::Pose:    return "pose";
        case ImageMethod::Depth:   return "depth";
    }
    return "none";
}

bool methodFromName(const std::string& name, ImageMethod& out) {
    for (const ImageMethod m : {ImageMethod::AsGiven, ImageMethod::Canny, ImageMethod::Pose, ImageMethod::Depth})
        if (name == methodName(m)) { out = m; return true; }
    return false;
}

CannyEdges cannyFromDetail(float detail) {
    const int high = static_cast<int>(std::lround(300.f - 250.f * detail));
    return {high / 2, high};
}

float detailFromCanny(const CannyEdges& canny) {
    return std::clamp((300.f - static_cast<float>(canny.high)) / 250.f, 0.0f, 1.0f);
}

ImageSpec givenFor(Reads reads, ImageSpec spec) {
    if (auto* given = std::get_if<AsGiven>(&spec)) given->crop = reads == Reads::Depth;
    return spec;
}

ImageSpec imageSpec(const CardSettings& card) {
    switch (card.method) {
        case ImageMethod::AsGiven: return givenFor(readsFromName(card.id), AsGiven{});
        case ImageMethod::Canny:   return cannyFromDetail(card.edgeDetail);
        case ImageMethod::Pose:    return PoseOf{card.detector, false};
        case ImageMethod::Depth:   return DepthOf{card.detector};
    }
    return AsGiven{};
}

void applyImageSpec(const ImageSpec& spec, CardSettings& card) {
    std::visit(Overloaded{
        [&](const AsGiven&) { card.method = ImageMethod::AsGiven; },
        [&](const CannyEdges& canny) {
            card.method = ImageMethod::Canny;
            if (canny.high > 0) card.edgeDetail = detailFromCanny(canny);
        },
        // The card has no choice of hands: a run from it draws the body only.
        [&](const PoseOf& pose) {
            card.method   = ImageMethod::Pose;
            card.detector = pose.detector;
        },
        [&](const DepthOf& depth) {
            card.method   = ImageMethod::Depth;
            card.detector = depth.detector;
        },
    }, spec);
}

Reads readsFromName(const std::string& id) {
    std::string lower = id;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower.find("pose") != std::string::npos)  return Reads::Pose;
    if (lower.find("depth") != std::string::npos) return Reads::Depth;
    if (lower.find("canny") != std::string::npos) return Reads::Edges;
    return Reads::Unknown;
}

std::string asGivenWarning(Reads reads, const ImageSpec& spec) {
    if (!std::holds_alternative<AsGiven>(spec)) return {};
    if (reads == Reads::Pose)
        return "This ControlNet reads a pose (a skeleton on black) and the control image is used as it is: "
               "if it is a photo, add --control-pose to detect the pose first";
    if (reads == Reads::Depth)
        return "This ControlNet reads a depth map (white for what is near) and the control image is used as it "
               "is: if it is a photo, add --control-depth to estimate its depth first";
    return {};
}

std::string fewStepsNote(int steps, float strength) {
    // The slider moves by 0.05: 0.5 itself is not "above".
    if (steps > kFewSteps || strength < kFewStepsStrength + 0.01f) return {};
    return "Few steps: try a strength near 0.5";
}

std::vector<ImageMethod> methodsFor(Reads reads) {
    switch (reads) {
        case Reads::Edges:   return {ImageMethod::Canny, ImageMethod::AsGiven};
        case Reads::Pose:    return {ImageMethod::Pose, ImageMethod::AsGiven};
        case Reads::Depth:   return {ImageMethod::Depth, ImageMethod::AsGiven};
        case Reads::Unknown: break;
    }
    return {ImageMethod::Canny, ImageMethod::Pose, ImageMethod::Depth, ImageMethod::AsGiven};
}

ImageMethod nextMethod(Reads reads, ImageMethod current, DetectorsInstalled installed) {
    const std::vector<ImageMethod> offered = methodsFor(reads);
    const auto usable = [&](ImageMethod m) {
        return !(m == ImageMethod::Pose && !installed.pose) && !(m == ImageMethod::Depth && !installed.depth);
    };
    const auto at = std::find(offered.begin(), offered.end(), current);
    std::size_t i = at == offered.end() ? 0 : (static_cast<std::size_t>(at - offered.begin()) + 1) % offered.size();
    // "Already a control image" is always usable, so this ends.
    while (!usable(offered[i])) i = (i + 1) % offered.size();
    return offered[i];
}

ImageMethod methodForNet(Reads reads, ImageMethod current) {
    if (current == ImageMethod::AsGiven) return current;
    switch (reads) {
        case Reads::Edges:   return ImageMethod::Canny;
        case Reads::Pose:    return ImageMethod::Pose;
        case Reads::Depth:   return ImageMethod::Depth;
        case Reads::Unknown: break;
    }
    return current;
}

Placement fitInside(int srcW, int srcH, int boxW, int boxH) {
    srcW = std::max(1, srcW); srcH = std::max(1, srcH);
    boxW = std::max(1, boxW); boxH = std::max(1, boxH);
    const auto scaled = [](long long a, long long b, long long by) {   // a * b / by, rounded
        return static_cast<int>((a * b + by / 2) / by);
    };
    Placement p{0, 0, boxW, boxH};
    if (static_cast<long long>(srcW) * boxH >= static_cast<long long>(srcH) * boxW)
        p.h = std::clamp(scaled(boxW, srcH, srcW), 1, boxH);   // wider than the box: bars above and below
    else
        p.w = std::clamp(scaled(boxH, srcW, srcH), 1, boxW);   // taller: bars left and right
    // One pixel of bar is a rounding, not another shape.
    if (p.h >= boxH - 1) p.h = boxH;
    if (p.w >= boxW - 1) p.w = boxW;
    p.x = (boxW - p.w) / 2;
    p.y = (boxH - p.h) / 2;
    return p;
}

Placement cropToShape(int srcW, int srcH, int boxW, int boxH) {
    srcW = std::max(1, srcW); srcH = std::max(1, srcH);
    boxW = std::max(1, boxW); boxH = std::max(1, boxH);
    Placement p{0, 0, srcW, srcH};
    const Placement fit = fitInside(srcW, srcH, boxW, boxH);
    if (fit.w == boxW && fit.h == boxH) return p;
    const auto scaled = [](long long a, long long b, long long by) {   // a * b / by, rounded
        return static_cast<int>((a * b + by / 2) / by);
    };
    if (fit.h < boxH) p.w = std::clamp(scaled(srcH, boxW, boxH), 1, srcW);   // wider than the box: the sides are cut
    else              p.h = std::clamp(scaled(srcW, boxH, boxW), 1, srcH);   // taller: the top and the bottom
    p.x = (srcW - p.w) / 2;
    p.y = (srcH - p.h) / 2;
    return p;
}

Padding padToShape(int srcW, int srcH, int boxW, int boxH) {
    srcW = std::max(1, srcW); srcH = std::max(1, srcH);
    boxW = std::max(1, boxW); boxH = std::max(1, boxH);
    const Placement fit = fitInside(srcW, srcH, boxW, boxH);
    Padding p{srcW, srcH, 0, 0};
    if (fit.w == boxW && fit.h == boxH) return p;
    if (fit.h < boxH)   // bars above and below
        p.canvasH = std::max(srcH, static_cast<int>((static_cast<long long>(srcW) * boxH + boxW / 2) / boxW));
    else
        p.canvasW = std::max(srcW, static_cast<int>((static_cast<long long>(srcH) * boxW + boxH / 2) / boxH));
    p.x = (p.canvasW - srcW) / 2;
    p.y = (p.canvasH - srcH) / 2;
    return p;
}

CardSettings clamped(CardSettings card) {
    card.edgeDetail = std::clamp(card.edgeDetail, 0.0f, 1.0f);
    card.strength   = std::clamp(card.strength, 0.0f, kStrengthMax);
    return card;
}

} // namespace controlnet
