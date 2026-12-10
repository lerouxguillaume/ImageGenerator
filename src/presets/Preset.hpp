#pragma once
#include <cstdint>
#include <string>
#include "../enum/enums.hpp"
#include "../prompt/Prompt.hpp"
#include "../controlnet/ControlImageSpec.hpp"
#include "../region/RegionPlan.hpp"

// The CONTROLNET card saved with a preset: only when it was on with an image.
// A preset without it leaves the card alone when applied.
struct PresetControl {
    bool                     enabled = false;
    controlnet::CardSettings settings;
    bool operator==(const PresetControl&) const = default;
};

// The REGIONS card saved with a preset: only when it was on with a text. The
// texts belong to the prompt, so a preset without it turns the card off.
struct PresetRegions {
    bool         enabled = false;
    region::Card card;
    bool operator==(const PresetRegions&) const = default;
};

struct Preset {
    std::string id;
    std::string name;
    Prompt      dsl;       // source of truth for prompts
    int         steps     = 20;
    float       cfg       = 7.0f;
    Sampler       sampler  = Sampler::DpmPp2M;        // kept as ids (sampling/SdSampler.hpp)
    NoiseSchedule schedule = NoiseSchedule::Karras;
    std::string modelId;   // stable model id (SettingsPanel::ModelEntry::id)
    int         width     = 0;
    int         height    = 0;
    PresetControl control;
    PresetRegions regions;
    uint64_t    createdAt = 0; // Unix seconds
};

// Snapshot of current UI state used as input for preset operations.
// Intentionally decoupled from ImageGeneratorView to avoid circular includes.
struct GenerationSettings {
    Prompt      dsl;
    std::string modelId;
    int         steps  = 20;
    float       cfg    = 7.0f;
    Sampler       sampler  = Sampler::DpmPp2M;
    NoiseSchedule schedule = NoiseSchedule::Karras;
    int         width  = 0;
    int         height = 0;
    PresetControl control;
    PresetRegions regions;
    std::string presetId; // empty if no preset is active
};
