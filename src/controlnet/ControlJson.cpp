#include "ControlJson.hpp"
#include "../platform/JsonFileIO.hpp"

namespace controlnet {

nlohmann::json cardToJson(const CardSettings& card) {
    nlohmann::json j = {{"id", card.id},
                        {"image", card.image},
                        {"method", methodName(card.method)},
                        {"edgeDetail", card.edgeDetail},
                        {"strength", card.strength}};
    // Only when one was chosen: a file without it means "the first installed".
    if (!card.detector.empty()) j["detector"] = card.detector;
    return j;
}

void cardFromJson(const nlohmann::json& j, CardSettings& card, int& skipped) {
    using JsonFileIO::readField;
    readField(j, "id",         card.id,         skipped);
    readField(j, "image",      card.image,      skipped);
    readField(j, "edgeDetail", card.edgeDetail, skipped);
    readField(j, "strength",   card.strength,   skipped);
    readField(j, "detector",   card.detector,   skipped);

    if (const auto m = j.find("method"); m != j.end()) {
        if (!m->is_string() || !methodFromName(m->get<std::string>(), card.method)) ++skipped;
    } else {
        // Before 2026-12-05: a switch, "detect the edges of the image".
        bool detectEdges = card.method == ImageMethod::Canny;
        readField(j, "detectEdges", detectEdges, skipped);
        card.method = detectEdges ? ImageMethod::Canny : ImageMethod::AsGiven;
    }
}

void writeRecordFields(nlohmann::json& block, const ImageSpec& spec) {
    const std::string name = recordName(spec);
    if (!name.empty()) block["preprocess"] = name;
    // A depth map given as it is and cut to the run's shape: the same key as
    // for a photo's depth, without "preprocess".
    if (const auto* given = std::get_if<AsGiven>(&spec); given && given->crop) block["depthCrop"] = true;
    if (const auto* canny = std::get_if<CannyEdges>(&spec)) {
        block["cannyLow"]  = canny->low;
        block["cannyHigh"] = canny->high;
    }
    if (const auto* pose = std::get_if<PoseOf>(&spec)) {
        if (!pose->detector.empty()) block["detector"]  = pose->detector;
        if (pose->hands)             block["poseHands"] = true;
    }
    if (const auto* depth = std::get_if<DepthOf>(&spec)) {
        if (!depth->detector.empty()) block["detector"] = depth->detector;
        // Absent in an image made before 2026-12-08: black bars then.
        if (!depth->bars) block["depthCrop"] = true;
    }
}

ImageSpec readRecordFields(const nlohmann::json& block) {
    const auto p = block.find("preprocess");
    const auto cropped = [&] {
        const auto crop = block.find("depthCrop");
        return crop != block.end() && crop->is_boolean() && crop->get<bool>();
    };
    if (p == block.end() || !p->is_string()) return AsGiven{cropped()};
    const auto detector = [&] {
        const auto v = block.find("detector");
        return v != block.end() && v->is_string() ? v->get<std::string>() : std::string();
    };
    if (p->get<std::string>() == recordName(CannyEdges{})) {
        CannyEdges canny{0, 0};
        if (const auto v = block.find("cannyLow");  v != block.end() && v->is_number_integer()) canny.low  = v->get<int>();
        if (const auto v = block.find("cannyHigh"); v != block.end() && v->is_number_integer()) canny.high = v->get<int>();
        return canny;
    }
    if (p->get<std::string>() == recordName(PoseOf{})) {
        PoseOf pose;
        pose.detector = detector();
        // On 2026-12-05, for some hours, the key was "poseDetector".
        if (const auto v = block.find("poseDetector"); pose.detector.empty() && v != block.end() && v->is_string())
            pose.detector = v->get<std::string>();
        if (const auto v = block.find("poseHands"); v != block.end() && v->is_boolean()) pose.hands = v->get<bool>();
        return pose;
    }
    if (p->get<std::string>() == recordName(DepthOf{})) {
        return DepthOf{detector(), !cropped()};
    }
    return AsGiven{};
}

} // namespace controlnet
