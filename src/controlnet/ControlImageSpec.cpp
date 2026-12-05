#include "ControlImageSpec.hpp"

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
    const int high = static_cast<int>(300.f - 250.f * detail + 0.5f);
    return {high / 2, high};
}

float detailFromCanny(const CannyEdges& canny) {
    return std::clamp((300.f - static_cast<float>(canny.high)) / 250.f, 0.0f, 1.0f);
}

ImageSpec imageSpec(const CardSettings& card) {
    switch (card.method) {
        case ImageMethod::AsGiven: return AsGiven{};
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

CardSettings clamped(CardSettings card) {
    card.edgeDetail = std::clamp(card.edgeDetail, 0.0f, 1.0f);
    card.strength   = std::clamp(card.strength, 0.0f, kStrengthMax);
    return card;
}

} // namespace controlnet
