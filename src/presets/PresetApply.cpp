// applyPresetToSettings lives apart from PresetManager.cpp so the preset
// load/save logic has no UI (SFML) dependency and can be built into domain_tests.
#include "PresetManager.hpp"
#include "../managers/Logger.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../ui/widgets/SettingsPanel.hpp"

// ── applyPresetToSettings ─────────────────────────────────────────────────────

void applyPresetToSettings(const Preset& preset, SettingsPanel& panel) {
    // The prompt goes back in the form it was saved in: its blocks when it has
    // them, else the one classic field (neutral SDXL text, no model boosters;
    // the compiler re-applies the correct model at generation time).
    panel.setPrompt(preset.dsl);
    // The REGIONS card: the preset's, or off (its texts belong to the prompt it
    // was saved with; the fields keep what they held).
    if (preset.regions.enabled) panel.setRegionCard(preset.regions.card);
    else                        panel.setRegionsOn(false);

    panel.generationParams.numSteps      = preset.steps;
    panel.generationParams.guidanceScale = preset.cfg;
    panel.generationParams.sampler       = preset.sampler;
    panel.generationParams.schedule      = preset.schedule;
    panel.generationParams.width         = preset.width;
    panel.generationParams.height        = preset.height;

    bool modelFound = false;
    for (int i = 0; i < static_cast<int>(panel.models.size()); ++i) {
        if (panel.models[static_cast<size_t>(i)].id == preset.modelId) {
            panel.selectedModelIdx = i;
            modelFound = true;
            break;
        }
    }
    if (!modelFound)
        Logger::info("applyPresetToSettings: model '" + preset.modelId
                     + "' not in model list — selectedModelIdx unchanged");

    panel.activePresetId = preset.id;
}
