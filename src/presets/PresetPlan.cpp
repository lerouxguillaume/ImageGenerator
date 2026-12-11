#include "PresetPlan.hpp"
#include "../size/ImageSize.hpp"

#include <algorithm>
#include <filesystem>
#include <system_error>

namespace presets {

namespace {

bool contains(const std::vector<std::string>& ids, const std::string& id) {
    return std::find(ids.begin(), ids.end(), id) != ids.end();
}

} // namespace

ApplyPlan planApply(const Preset& preset, const Installed& installed) {
    ApplyPlan plan;
    plan.prompt   = preset.dsl;
    if (preset.regions.enabled) plan.regions = preset.regions.card;
    plan.steps    = preset.steps;
    plan.cfg      = preset.cfg;
    plan.sampler  = preset.sampler;
    plan.schedule = preset.schedule;

    // The model, by its stable id. A preset saved with no model names none:
    // nothing to say then.
    plan.modelId = preset.modelId;
    const auto model = std::find_if(installed.models.begin(), installed.models.end(),
        [&](const models::Entry& m) { return m.id == preset.modelId; });
    plan.modelFound = model != installed.models.end();
    if (!plan.modelFound && !preset.modelId.empty())
        plan.notes.push_back("Model not installed: " + preset.modelId);

    // The size on the family selected after the preset (no `from`: the
    // preset's size is its own, not one typed for the model of before).
    const ModelType family = plan.modelFound ? model->type : installed.currentFamily;
    const imagesize::Size size = imagesize::fitFamily({preset.width, preset.height}, family);
    plan.width  = size.w;
    plan.height = size.h;

    // The CONTROLNET card: each thing missing is said, as Reuse does.
    if (preset.control.enabled) {
        controlnet::CardSettings card = preset.control.settings;
        const bool controlInstalled = std::any_of(installed.controlNets.begin(), installed.controlNets.end(),
            [&](const controlnet::Entry& e) { return e.id == card.id; });
        std::error_code ec;
        const bool imageFound = std::filesystem::is_regular_file(card.image, ec);
        if (!controlInstalled)
            plan.notes.push_back("ControlNet not installed: " + controlnet::displayName(card.id));
        if (!imageFound)
            plan.notes.push_back("ControlNet image not found: "
                                 + std::filesystem::path(card.image).filename().string());
        if (controlInstalled && imageFound) {
            // The detector counts only for the method that uses one.
            const std::vector<std::string>* detectorIds =
                card.method == controlnet::ImageMethod::Pose  ? &installed.poseDetectorIds
              : card.method == controlnet::ImageMethod::Depth ? &installed.depthDetectorIds
              : nullptr;
            if (detectorIds && !card.detector.empty() && !contains(*detectorIds, card.detector)) {
                plan.notes.push_back(std::string(card.method == controlnet::ImageMethod::Pose ? "Pose" : "Depth")
                                     + " detector not installed: " + card.detector);
                card.detector.clear();   // the first one installed
            }
            plan.control = card;
        }
    }
    return plan;
}

} // namespace presets
