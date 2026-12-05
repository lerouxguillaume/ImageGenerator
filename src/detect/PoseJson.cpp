#include "PoseJson.hpp"

#include <cmath>

namespace detect {

namespace {

using nlohmann::json;

// Five decimals: a hundredth of a pixel on a 1000 pixel image.
double tidy(float v) { return std::round(static_cast<double>(v) * 1e5) / 1e5; }

template <std::size_t N>
json pointsToJson(const std::array<Keypoint, N>& points) {
    json list = json::array();
    for (const Keypoint& k : points) list.push_back({tidy(k.x), tidy(k.y), tidy(k.score)});
    return list;
}

bool numbers(const json& j, std::size_t count) {
    if (!j.is_array() || j.size() != count) return false;
    for (const json& v : j)
        if (!v.is_number()) return false;
    return true;
}

template <std::size_t N>
bool pointsFromJson(const json& person, const char* key, std::array<Keypoint, N>& out) {
    const auto it = person.find(key);
    if (it == person.end() || !it->is_array() || it->size() != N) return false;
    for (std::size_t i = 0; i < N; ++i) {
        const json& p = (*it)[i];
        if (!numbers(p, 3)) return false;
        out[i] = {p[0].get<float>(), p[1].get<float>(), p[2].get<float>()};
    }
    return true;
}

} // namespace

json poseToJson(const Pose& pose) {
    json people = json::array();
    for (const Person& p : pose.people) {
        people.push_back({
            {"box", {tidy(p.box.x0), tidy(p.box.y0), tidy(p.box.x1), tidy(p.box.y1), tidy(p.box.score)}},
            {"body", pointsToJson(p.body)},
            {"leftHand", pointsToJson(p.leftHand)},
            {"rightHand", pointsToJson(p.rightHand)},
            {"face", pointsToJson(p.face)},
            {"feet", pointsToJson(p.feet)},
        });
    }
    return {{"personFound", pose.personFound}, {"people", std::move(people)}};
}

std::optional<Pose> poseFromJson(const json& j) {
    if (!j.is_object()) return std::nullopt;
    const auto people = j.find("people");
    if (people == j.end() || !people->is_array()) return std::nullopt;
    Pose pose;
    if (const auto found = j.find("personFound"); found != j.end() && found->is_boolean())
        pose.personFound = found->get<bool>();
    for (const json& entry : *people) {
        if (!entry.is_object()) return std::nullopt;
        Person p;
        const auto box = entry.find("box");
        if (box == entry.end() || !numbers(*box, 5)) return std::nullopt;
        p.box = {(*box)[0].get<float>(), (*box)[1].get<float>(), (*box)[2].get<float>(),
                 (*box)[3].get<float>(), (*box)[4].get<float>()};
        if (!pointsFromJson(entry, "body", p.body) || !pointsFromJson(entry, "leftHand", p.leftHand)
            || !pointsFromJson(entry, "rightHand", p.rightHand) || !pointsFromJson(entry, "face", p.face)
            || !pointsFromJson(entry, "feet", p.feet))
            return std::nullopt;
        pose.people.push_back(p);
    }
    return pose;
}

} // namespace detect
