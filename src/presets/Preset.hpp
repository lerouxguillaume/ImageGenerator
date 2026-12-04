#pragma once
#include <cstdint>
#include <string>
#include "../prompt/Prompt.hpp"

// The CONTROLNET card saved with a preset: only when it was on with an image.
// A preset without it leaves the card alone when applied.
struct PresetControl {
    bool        enabled     = false;
    std::string id;                  // ControlNet (folder name)
    std::string image;               // path of the image given
    bool        detectEdges = true;
    float       edgeDetail  = 0.4f;  // 0 to 1
    float       strength    = 1.0f;  // 0 to 2
    bool operator==(const PresetControl&) const = default;
};

struct Preset {
    std::string id;
    std::string name;
    Prompt      dsl;       // source of truth for prompts
    int         steps     = 20;
    float       cfg       = 7.0f;
    std::string modelId;   // stable model id (SettingsPanel::ModelEntry::id)
    int         width     = 0;
    int         height    = 0;
    PresetControl control;
    uint64_t    createdAt = 0; // Unix seconds
};

// Snapshot of current UI state used as input for preset operations.
// Intentionally decoupled from ImageGeneratorView to avoid circular includes.
struct GenerationSettings {
    Prompt      dsl;
    std::string modelId;
    int         steps  = 20;
    float       cfg    = 7.0f;
    int         width  = 0;
    int         height = 0;
    PresetControl control;
    std::string presetId; // empty if no preset is active
};
