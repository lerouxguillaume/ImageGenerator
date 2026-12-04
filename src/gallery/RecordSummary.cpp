#include "RecordSummary.hpp"

#include "../prompt/PromptCompiler.hpp"

#include <cmath>
#include <cstdio>

namespace gallery {

namespace {

// 7.5 → "7.5", 7.0 → "7", 0.45 → "0.45".
std::string number(float v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.6g", std::round(static_cast<double>(v) * 10000.0) / 10000.0);
    return buf;
}

std::string size(int w, int h) {
    return std::to_string(w) + " \xc3\x97 " + std::to_string(h);   // ×
}

std::string withoutExtension(const std::string& fileName) {
    const auto dot = fileName.find_last_of('.');
    return dot == std::string::npos || dot == 0 ? fileName : fileName.substr(0, dot);
}

} // namespace

std::vector<InfoRow> summarize(const GenerationRecord& r, bool modelInstalled) {
    std::vector<InfoRow> rows;

    // The prompt as typed. A record without it (written by something else than
    // the app's window) falls back to the strings the text encoders received.
    const bool typed = r.prompt.subject || !r.prompt.positive.empty() || !r.prompt.negative.empty();
    const ModelType type = r.modelType == "sdxl" ? ModelType::SDXL : ModelType::SD15;
    const std::string positive = typed ? PromptCompiler::compile(r.prompt, type) : r.compiledPrompt;
    const std::string negative = typed ? PromptCompiler::compileNegative(r.prompt) : r.compiledNegative;
    rows.push_back({"PROMPT", positive.empty() ? "(empty)" : positive, true});
    if (!negative.empty()) rows.push_back({"NEGATIVE", negative, true});

    std::string model = !r.modelName.empty() ? r.modelName : r.modelId;
    if (model.empty()) model = "(unknown)";
    else if (!modelInstalled) model += " (not installed)";
    rows.push_back({"MODEL", model});

    rows.push_back({"SEED", std::to_string(r.seed)});
    rows.push_back({"STEPS", std::to_string(r.steps)});

    std::string cfg = number(r.cfg);
    if (r.negativeCfg > 0.0f) cfg += ", negative " + number(r.negativeCfg);
    if (r.cfgRescale > 0.0f)  cfg += ", rescale " + number(r.cfgRescale);
    rows.push_back({"CFG", cfg});

    rows.push_back({"SIZE", size(r.width, r.height)});
    if (r.hires.enabled) {
        std::string hires = size(r.hires.width, r.hires.height) + ", " + r.hires.mode
                          + ", strength " + number(r.hires.strength);
        if (r.hires.steps > 0) hires += ", " + std::to_string(r.hires.steps) + " steps";
        rows.push_back({"HIRES", hires});
    }
    for (const auto& lora : r.loras)
        rows.push_back({"LORA", withoutExtension(lora.file) + "  " + number(lora.scale)});
    if (r.img2img.enabled)
        rows.push_back({"SOURCE", r.img2img.source + ", strength " + number(r.img2img.strength)});

    return rows;
}

} // namespace gallery
