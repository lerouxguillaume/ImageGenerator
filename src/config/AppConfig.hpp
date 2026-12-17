#pragma once
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "../controlnet/ControlCardState.hpp"

struct PromptEnhancerConfig {
    bool        enabled  = false;
    std::string modelDir;           // path to the ort-genai model directory
    bool operator==(const PromptEnhancerConfig&) const = default;
};

// Per-model overrides. Any field left at its zero value falls back to the
// corresponding global default in AppConfig.
struct ModelDefaults {
    std::string positivePrompt;       // empty  → use global default
    std::string negativePrompt;       // empty  → use global default
    int         numSteps      = 0;    // 0      → use global default
    float       guidanceScale = 0.f;  // 0      → use global default
    std::string llmHint;              // plain-English style hint for the LLM enhancer
                                      // empty  → fall back to positivePrompt as style example
    std::vector<std::string> qualityBoosters; // tokens appended as normal DSL tokens at generation time
    bool operator==(const ModelDefaults&) const = default;
};

// Persisted application settings. Saved to / loaded from config.json in the
// working directory. All paths are relative to the working directory unless
// the user enters an absolute path.
// The window's settings are held and written by settings::Store
// (SettingsStore.hpp): nothing else calls save() on them.
// The "version" written in config.json. To raise when a field changes meaning.
inline constexpr int kConfigVersion = 1;

struct AppConfig {
    std::string outputDir    = "assets/generated"; // Directory where generated images are written
    std::string loraBaseDir  = "loras";            // Directory scanned for .safetensors LoRA files

    // Image upscalers: the directory scanned for .onnx files (each with an
    // optional "<stem>.json" description), and the id (file stem) of the one in
    // use. An id that is empty or no longer there: the first of the directory.
    std::string upscalerDir  = "upscalers";
    std::string upscalerId   = "realesrgan_x4plus";

    // ControlNets: the directory scanned for folders made by
    // scripts/export_controlnet.py.
    std::string controlnetDir = "controlnets";
    // Detectors (a pose, for a pose ControlNet): one folder per detector.
    std::string detectorDir = "detectors";
    // The CONTROLNET card as it was left, so a restart comes back on it
    // (controlnet::SavedCard).
    using ControlCard = controlnet::SavedCard;
    ControlCard controlCard;

    // Stable id (models::Entry::id) of the model selected on the Generate screen,
    // so a restart comes back on it. Empty, or no longer registered: first model.
    std::string lastModelId;

    // The folder of the last file chosen in the import dialog, so the first
    // Browse after a start opens there (QA pass 20, G2: with none, Windows gave
    // the last folder of another chooser of the app). Empty: where the system
    // opens it.
    std::string importDir;

    // The datasets opened last on the Train screen, the last one first: it is
    // opened again when the screen is. A dataset is any folder the user chose
    // (src/train/TrainScreen.hpp, withRecent).
    std::vector<std::string> trainDatasets;
    // The original .safetensors named on the Train screen for a model, by model
    // id: for a model whose import left no record of it (import_source.json).
    std::map<std::string, std::string> trainCheckpoints;
    // "Then make the sheet of its files" on the Train step: a training that
    // ends done has its sheet made (the Pick the best step's prompt and seed).
    bool trainSheetAfter = true;

    // Form of the PROMPT card: false = Classic (one field), true = Blocks (one
    // field per block).
    bool promptBlocks = false;

    int   defaultNumSteps      = 25;
    float defaultGuidanceScale = 7.0f;

    // Per-model overrides, keyed by model folder name (e.g. "anything_v5").
    // Missing fields fall back to the global defaults above.
    std::map<std::string, ModelDefaults> modelConfigs;

    // Offline LLM prompt enhancer. Disabled by default; set enabled=true and
    // point modelDir at an ort-genai compatible model (e.g. Phi-3 Mini ONNX).
    PromptEnhancerConfig promptEnhancer;

    // Load from configPath. Absent file → defaults. A wrong-typed value costs only
    // that field (it keeps its default); an unparsable file → the values of
    // <configPath>.bak (the save before the last), or the defaults when that one
    // cannot be read either. In both failure cases the original is first copied
    // to <configPath>.corrupt, because the next save() rewrites the file.
    static AppConfig load(const std::string& configPath = "config.json");

    // The values of the file at configPath, and nothing written, renamed or
    // logged: for a command-line run, which must leave the app's settings as
    // they are. None when the file cannot be opened or is not a JSON object.
    // `skipped`: the count of wrong-typed values, whose fields have the default.
    static std::optional<AppConfig> read(const std::string& configPath, int* skipped = nullptr);

    // Persist current values to configPath. False when the file could not be
    // written (logged as an error), with the reason in `error`.
    bool save(const std::string& configPath = "config.json", std::string* error = nullptr) const;

    bool operator==(const AppConfig&) const = default;

    // What a model starts from, for the window when the model is selected and
    // for a command that is given no --steps or --guidance: the model's own
    // value when it has one, else the global one. `modelDefaults`: the model's
    // entry, null when it has none.
    const ModelDefaults* modelDefaults(const std::string& modelId) const {
        const auto it = modelConfigs.find(modelId);
        return it != modelConfigs.end() ? &it->second : nullptr;
    }
    int stepsFor(const std::string& modelId) const {
        const ModelDefaults* md = modelDefaults(modelId);
        return md && md->numSteps > 0 ? md->numSteps : defaultNumSteps;
    }
    float guidanceFor(const std::string& modelId) const {
        const ModelDefaults* md = modelDefaults(modelId);
        return md && md->guidanceScale > 0.f ? md->guidanceScale : defaultGuidanceScale;
    }
};
