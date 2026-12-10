#pragma once
// A preset written into the Generate screen's panel: window code, apart from
// presets/ (whose load and save have no UI dependency and are in domain_tests).
#include "../models/ModelSelection.hpp"
#include "../presets/Preset.hpp"

class SettingsPanel;

// Replaces ALL relevant SettingsPanel fields with preset values (no merge).
// Selects preset.modelId (models::Entry::id) as a restore: the preset's steps
// and CFG are not overwritten by the model's defaults. A model not in the list
// is logged and the selection left as it is. Returns what the selection did.
models::Change applyPresetToSettings(const Preset& preset, SettingsPanel& panel);
