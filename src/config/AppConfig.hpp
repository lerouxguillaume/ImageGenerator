#pragma once
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "../controlnet/ControlImageSpec.hpp"

struct PromptEnhancerConfig {
    bool        enabled  = false;
    std::string modelDir;           // path to the ort-genai model directory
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
};

// Persisted application settings. Saved to / loaded from config.json in the
// working directory. All paths are relative to the working directory unless
// the user enters an absolute path.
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
    // The CONTROLNET card as it was left, so a restart comes back on it.
    // `settings.id` is the ControlNet of the family in use when it was written;
    // `idSd15` / `idSdxl` the one chosen for each family (QA pass 16: a start on
    // a model of the other family lost the first family's choice). A file from
    // before 2026-12-08 has `id` only: both are read from it.
    struct ControlCard {
        bool                     on = false;
        controlnet::CardSettings settings;
        std::string              idSd15;
        std::string              idSdxl;
        bool operator==(const ControlCard&) const = default;
    } controlCard;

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
    static std::optional<AppConfig> read(const std::string& configPath);

    // Persist current values to configPath.
    void save(const std::string& configPath = "config.json") const;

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
