#pragma once
// A preset written into the Generate screen's panel: window code, apart from
// presets/ (whose load and save have no UI dependency and are in domain_tests).
#include "../presets/Preset.hpp"

class SettingsPanel;

// Replaces ALL relevant SettingsPanel fields with preset values (no merge).
// Finds preset.modelId in panel.models (by ModelEntry::id) and sets selectedModelIdx accordingly.
// Logs a warning if modelId is not found; selectedModelIdx is left unchanged.
void applyPresetToSettings(const Preset& preset, SettingsPanel& panel);
