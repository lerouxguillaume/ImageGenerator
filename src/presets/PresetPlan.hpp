#pragma once
// A preset applied: what the Generate screen takes from it, decided against
// what is installed now. Headless, so the window (SFML today, Qt after the
// port) only writes the plan into its own state, and the tests check the
// rules. The other door to the same panel, Reuse, is gallery::planReuse.
#include "Preset.hpp"
#include "../controlnet/ControlNetCatalog.hpp"
#include "../controlnet/ControlImageSpec.hpp"
#include "../models/ModelSelection.hpp"
#include "../region/RegionPlan.hpp"

#include <optional>
#include <string>
#include <vector>

namespace presets {

// What is installed now, as far as a preset depends on it.
struct Installed {
    std::vector<models::Entry>     models;        // the model list
    ModelType                      currentFamily = ModelType::SD15;   // of the selected model
    std::vector<controlnet::Entry> controlNets;
    std::vector<std::string>       poseDetectorIds;
    std::vector<std::string>       depthDetectorIds;
};

// Every value the panel takes: a preset replaces them all (no merge).
struct ApplyPlan {
    Prompt                      prompt;     // in the form it was saved in (blocks or classic)
    // The REGIONS card on with this, or off (its fields keep their texts:
    // they belong to the prompt it was saved with).
    std::optional<region::Card> regions;
    int                         steps = 20;
    float                       cfg   = 7.0f;
    Sampler                     sampler  = Sampler::DpmPp2M;
    NoiseSchedule               schedule = NoiseSchedule::Karras;
    // The preset's size fitted to the family of the model selected after it
    // (imagesize::fitFamily): a named size of the other family becomes this
    // family's.
    int                         width  = 0;
    int                         height = 0;
    // Selected as a restore (models::By::Restore), so its steps and CFG stay.
    // Not in the list: the selection stays as it is.
    std::string                 modelId;
    bool                        modelFound = false;
    // The CONTROLNET card on with these, or off (it keeps its values). On only
    // when the preset was saved with it, the ControlNet is installed and its
    // image is there. A Pose or Depth detector that is not installed is
    // cleared: the first one installed reads the photo.
    std::optional<controlnet::CardSettings> control;
    // One sentence per thing that could not be restored; empty when all was.
    std::vector<std::string>    notes;
};

ApplyPlan planApply(const Preset& preset, const Installed& installed);

} // namespace presets
