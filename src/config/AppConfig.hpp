#pragma once
#include <map>
#include <string>
#include <vector>

struct LoraEntry {
    std::string path;       // path to .safetensors file (relative to working dir)
    float       scale = 1.0f;

    bool operator==(const LoraEntry& o) const { return path == o.path && scale == o.scale; }
};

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
    std::vector<LoraEntry>   loras;           // LoRA adapters (empty = none)
    std::vector<std::string> qualityBoosters; // tokens appended as normal DSL tokens at generation time
};

// Persisted application settings. Saved to / loaded from config.json in the
// working directory. All paths are relative to the working directory unless
// the user enters an absolute path.
struct AppConfig {
    std::string outputDir    = "assets/generated"; // Directory where generated images are written
    std::string loraBaseDir  = "loras";            // Directory scanned for .safetensors LoRA files

    // Image upscalers: the directory scanned for .onnx files (each with an
    // optional "<stem>.json" description), and the id (file stem) of the one in
    // use. An id that is empty or no longer there: the first of the directory.
    // docs/10_pipeline/upscaler.md
    std::string upscalerDir  = "upscalers";
    std::string upscalerId   = "realesrgan_x4plus";

    // ControlNets: the directory scanned for folders made by
    // scripts/export_controlnet.py. docs/10_pipeline/controlnet.md
    std::string controlnetDir = "controlnets";
    // The CONTROLNET card as it was left, so a restart comes back on it.
    struct ControlCard {
        bool        on          = false;
        std::string id;                  // ControlNet (folder name)
        std::string image;               // path of the image given
        bool        detectEdges = true;
        float       edgeDetail  = 0.4f;  // 0 to 1
        float       strength    = 1.0f;  // 0 to 2
        bool operator==(const ControlCard&) const = default;
    } controlCard;

    // Stable id (ModelEntry::id) of the model selected on the Generate screen,
    // so a restart comes back on it. Empty, or no longer registered: first model.
    std::string lastModelId;

    // Form of the PROMPT card: false = Classic (one field), true = Blocks (one
    // field per block). docs/85_prompt/prompt_dsl.md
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
    // that field (it keeps its default); an unparsable file → defaults. In both
    // failure cases the original is first copied to <configPath>.corrupt, because
    // the next save() rewrites the file.
    static AppConfig load(const std::string& configPath = "config.json");

    // Persist current values to configPath.
    void save(const std::string& configPath = "config.json") const;
};
