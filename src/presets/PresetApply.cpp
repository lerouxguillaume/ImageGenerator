// applyPresetToSettings lives apart from PresetManager.cpp so the preset
// load/save logic has no UI (SFML) dependency and can be built into domain_tests.
#include "PresetManager.hpp"
#include "../managers/Logger.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../ui/widgets/SettingsPanel.hpp"

// ── applyPresetToSettings ─────────────────────────────────────────────────────

void applyPresetToSettings(const Preset& preset, SettingsPanel& panel) {
    // Compile DSL to display text using neutral (SDXL) form — no model-specific boosters.
    // The compiler re-applies the correct model at generation time.
    panel.positiveArea.setText(PromptCompiler::compile(preset.dsl, ModelType::SDXL));
    panel.negativeArea.setText(PromptCompiler::compileNegative(preset.dsl));

    panel.generationParams.numSteps      = preset.steps;
    panel.generationParams.guidanceScale = preset.cfg;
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
