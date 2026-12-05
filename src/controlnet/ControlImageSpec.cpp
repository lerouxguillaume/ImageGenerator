#include "ControlImageSpec.hpp"

#include <algorithm>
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
    }, spec);
}

std::string sourcePhrase(const ImageSpec& spec) {
    return std::visit(Overloaded{
        [](const AsGiven&)    { return std::string(); },
        [](const CannyEdges&) { return std::string("edges of "); },
        [](const PoseOf&)     { return std::string("pose of "); },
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
    }, spec);
}

const char* methodName(ImageMethod method) {
    switch (method) {
        case ImageMethod::AsGiven: return "none";
        case ImageMethod::Canny:   return "canny";
        case ImageMethod::Pose:    return "pose";
    }
    return "none";
}

bool methodFromName(const std::string& name, ImageMethod& out) {
    for (const ImageMethod m : {ImageMethod::AsGiven, ImageMethod::Canny, ImageMethod::Pose})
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
        case ImageMethod::Pose:    return PoseOf{};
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
        // The card has no choice of detector or of hands yet: a run from it
        // uses the first detector installed, body only.
        [&](const PoseOf&) { card.method = ImageMethod::Pose; },
    }, spec);
}

CardSettings clamped(CardSettings card) {
    card.edgeDetail = std::clamp(card.edgeDetail, 0.0f, 1.0f);
    card.strength   = std::clamp(card.strength, 0.0f, kStrengthMax);
    return card;
}

} // namespace controlnet
