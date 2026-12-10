#include "PresetApply.hpp"
#include "../managers/Logger.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../ui/widgets/SettingsPanel.hpp"

// ── applyPresetToSettings ─────────────────────────────────────────────────────

models::Change applyPresetToSettings(const Preset& preset, SettingsPanel& panel) {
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

    const models::Change change = panel.modelSelection.select(preset.modelId, models::By::Restore);
    if (!panel.modelSelection.find(preset.modelId))
        Logger::info("applyPresetToSettings: model '" + preset.modelId
                     + "' not in model list — the selection is unchanged");

    panel.activePresetId = preset.id;
    return change;
}
