#include "../sampling/SdSampler.hpp"
#include "RecordSummary.hpp"
#include <algorithm>

#include "../prompt/PromptBlocks.hpp"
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

// What an inpainted area started from, after "inpainted": nothing for the
// source as it was.
std::string fillPhrase(const std::string& fill, const std::string& colour) {
    if (fill == "surroundings") return " over its surroundings";
    if (fill == "colour")       return " over a plain colour" + (colour.empty() ? std::string() : " (#" + colour + ")");
    if (fill == "noise")        return " over noise";
    return {};
}

std::string withoutExtension(const std::string& fileName) {
    const auto dot = fileName.find_last_of('.');
    return dot == std::string::npos || dot == 0 ? fileName : fileName.substr(0, dot);
}

std::string fileNameOf(const std::string& path) {
    const auto slash = path.find_last_of("/\\");
    return slash == std::string::npos ? path : path.substr(slash + 1);
}

bool hasTypedPrompt(const GenerationRecord& r) {
    return r.prompt.subject || !r.prompt.positive.empty() || !r.prompt.negative.empty();
}

// The typed prompt as one text. The compile is the same for every family (its
// family argument is not used), so the record's family is not read for it.
std::string typedPositive(const GenerationRecord& r) {
    return PromptCompiler::compile(r.prompt, ModelType::SDXL);
}

} // namespace

ReusePlan planReuse(const GenerationRecord& r, const std::vector<ReuseModel>& models,
                    int currentModel, const std::vector<std::string>& loraFiles,
                    const ReuseControl& control) {
    ReusePlan plan;

    const bool typed = hasTypedPrompt(r);
    plan.positive = typed ? typedPositive(r) : r.compiledPrompt;
    plan.negative = typed ? PromptCompiler::compileNegative(r.prompt) : r.compiledNegative;
    plan.inBlocks = typed && prompt_blocks::valid(r.prompt);

    plan.modelIndex = currentModel;
    bool found = false;
    for (int i = 0; !r.otherTool.enabled && i < static_cast<int>(models.size()); ++i)
        if (models[static_cast<std::size_t>(i)].id == r.modelId) {
            plan.modelIndex = i;
            found = true;
            break;
        }
    if (r.otherTool.enabled) {
        // Another tool's text names its model as that tool calls it: it is
        // not looked for, the selected model stays.
        if (!r.modelName.empty())
            plan.notes.push_back("Model of the image: " + r.modelName + " (the selected one is kept)");
    } else if (!found) {
        const std::string name = !r.modelName.empty() ? r.modelName : r.modelId;
        plan.notes.push_back(name.empty() ? "Model unknown" : "Model not installed: " + name);
    }
    plan.keepSize = r.width <= 0 || r.height <= 0;
    if (!r.otherTool.sampler.empty()) {
        plan.keepSampler = true;
        plan.notes.push_back("Sampler not in the app: " + r.otherTool.sampler + " (the selected one is kept)");
    }
    if (r.otherTool.enabled && r.hires.enabled && r.hires.mode == "upscaler")
        plan.notes.push_back("Hires upscaler of the image: " + r.hires.upscalerName + " (the one chosen here is used)");

    const bool lorasUsable = plan.modelIndex >= 0 && plan.modelIndex < static_cast<int>(models.size())
                          && models[static_cast<std::size_t>(plan.modelIndex)].loraCompatible;
    if (!r.loras.empty() && !lorasUsable) {
        plan.notes.push_back("LoRAs not applied: the selected model takes none");
    } else {
        std::string missing;
        for (const auto& lora : r.loras) {
            int index = -1;
            for (int i = 0; i < static_cast<int>(loraFiles.size()); ++i)
                if (fileNameOf(loraFiles[static_cast<std::size_t>(i)]) == lora.file) { index = i; break; }
            if (index >= 0) plan.loras.push_back({index, lora.scale});
            else missing += (missing.empty() ? "" : ", ") + withoutExtension(lora.file);
        }
        if (!missing.empty()) plan.notes.push_back("LoRA not found: " + missing);
    }

    // A prompt per region: the card takes the parts of its layouts only, and
    // has no weight for the prompt alone.
    if (!r.regions.empty()) {
        plan.regions = region::cardOf(r.regions);
        if (!plan.regions)
            plan.notes.push_back(r.regions.size() == 1
                ? std::string("Made with 1 region that is not a layout of the Regions card: not restored")
                : "Made with " + std::to_string(r.regions.size())
                      + " regions that are not a layout of the Regions card: not restored");
        else if (r.regionBase > 0.0f)
            plan.notes.push_back("Regions: the weight of the prompt alone (" + number(r.regionBase)
                                 + ") is not restored");
    }
    if (r.img2img.enabled && r.img2img.source.empty())
        plan.notes.push_back("Made from an image the text does not name: it is not restored");
    else if (r.img2img.enabled)
        plan.notes.push_back(r.img2img.inpaint
            ? "Inpainted from " + r.img2img.source + ": the source and the mask are not restored"
            : "Made with Edit from " + r.img2img.source + ": the source is not restored");
    if (r.control.enabled) {
        const bool installed = std::find(control.installedIds.begin(), control.installedIds.end(),
                                         r.control.model) != control.installedIds.end();
        if (!installed)
            plan.notes.push_back("ControlNet not installed: "
                                 + (r.control.modelName.empty() ? r.control.model : r.control.modelName));
        if (!control.imageFound)
            plan.notes.push_back("ControlNet image not found: " + r.control.source);
        plan.controlOn = installed && control.imageFound;
        // A pose or a depth map made with a detector that is no longer there:
        // another one reads the photo, and the result may differ a little.
        const auto missing = [&](const std::string& id, const std::vector<std::string>& installedIds,
                                 const char* what) {
            if (id.empty() || std::find(installedIds.begin(), installedIds.end(), id) != installedIds.end())
                return;
            plan.controlOtherDetector = true;
            plan.notes.push_back(std::string(what) + " detector not installed: " + id);
        };
        if (const auto* pose = std::get_if<controlnet::PoseOf>(&r.control.image))
            missing(pose->detector, control.poseDetectorIds, "Pose");
        if (const auto* depth = std::get_if<controlnet::DepthOf>(&r.control.image))
            missing(depth->detector, control.depthDetectorIds, "Depth");
    }

    return plan;
}

std::vector<InfoRow> summarize(const GenerationRecord& r, bool modelInstalled) {
    std::vector<InfoRow> rows;

    // The prompt as typed. A record without it (written by something else than
    // the app's window) falls back to the strings the text encoders received.
    const bool typed = hasTypedPrompt(r);
    const std::string positive = typed ? typedPositive(r) : r.compiledPrompt;
    const std::string negative = typed ? PromptCompiler::compileNegative(r.prompt) : r.compiledNegative;
    if (r.otherTool.enabled) rows.push_back({"MADE BY", "another tool (its \"parameters\" text)"});
    rows.push_back({"PROMPT", positive.empty() ? "(empty)" : positive, true});
    // A prompt per region: where each is, then its text. The weight of the
    // prompt alone, when it has one, is the whole image's: a row of its own
    // after them (QA pass 20, A6: it was written on the first region's row).
    for (const region::Region& region : r.regions)
        rows.push_back({"REGION", region::place(region) + ": " + region.text, true});
    if (!r.regions.empty() && r.regionBase > 0.0f)
        rows.push_back({"REGION", "everywhere: the prompt alone at " + number(r.regionBase), true});
    if (!negative.empty()) rows.push_back({"NEGATIVE", negative, true});

    std::string model = !r.modelName.empty() ? r.modelName : r.modelId;
    if (model.empty()) model = "(unknown)";
    else if (r.otherTool.enabled) model += " (as the other tool names it)";
    else if (!modelInstalled) model += " (not installed)";
    rows.push_back({"MODEL", model});

    rows.push_back({"SEED", std::to_string(r.seed)});
    rows.push_back({"STEPS", std::to_string(r.steps)});
    rows.push_back({"SAMPLER", !r.otherTool.sampler.empty()
        ? r.otherTool.sampler + " (not in the app)"
        : sd::samplerLabel(sd::samplerFromId(r.sampler).value_or(Sampler::DpmPp2M),
                           sd::scheduleFromId(r.schedule).value_or(NoiseSchedule::Karras))});

    std::string cfg = number(r.cfg);
    if (r.negativeCfg > 0.0f) cfg += ", negative " + number(r.negativeCfg);
    if (r.cfgRescale > 0.0f)  cfg += ", rescale " + number(r.cfgRescale);
    rows.push_back({"CFG", cfg});

    // The size the image was generated at. An upscale has its own row with the
    // size of the file: say which is which (QA pass 16 read this one as wrong).
    rows.push_back({"SIZE", size(r.width, r.height) + (r.upscale.enabled ? ", as generated" : "")});
    if (r.hires.enabled) {
        std::string mode = r.hires.mode;
        if (mode == "upscaler") {
            const std::string& name = !r.hires.upscalerName.empty() ? r.hires.upscalerName : r.hires.upscaler;
            if (!name.empty()) mode += " " + name;
        }
        std::string hires = size(r.hires.width, r.hires.height) + ", " + mode
                          + ", strength " + number(r.hires.strength);
        if (r.hires.steps > 0) hires += ", " + std::to_string(r.hires.steps) + " steps";
        rows.push_back({"HIRES", hires});
    }
    for (const auto& lora : r.loras)
        rows.push_back({"LORA", withoutExtension(lora.file) + "  " + number(lora.scale)});
    if (r.img2img.enabled)
        rows.push_back({"SOURCE", (r.img2img.source.empty() ? std::string("an image not named") : r.img2img.source)
                                      + ", strength " + number(r.img2img.strength)
                                      + (r.img2img.extend.any()
                                             ? ", extended by " + outpaint::describe(r.img2img.extend) : "")
                                      + (r.img2img.inpaint ? ", inpainted" : "")
                                      + (r.img2img.inpaint ? fillPhrase(r.img2img.fill, r.img2img.fillColour) : "")
                                      + (r.img2img.inpaint && r.img2img.feather >= 0
                                             ? ", soft edge " + std::to_string(r.img2img.feather) + " px" : "")});
    if (r.control.enabled) {
        const std::string& name = !r.control.modelName.empty() ? r.control.modelName : r.control.model;
        // A photo's depth is cut to the run's shape since 2026-12-08; an image
        // of before had black bars and says nothing (QA pass 20, B2: the row
        // did not tell the two apart).
        const auto* depth = std::get_if<controlnet::DepthOf>(&r.control.image);
        const auto* given = std::get_if<controlnet::AsGiven>(&r.control.image);
        rows.push_back({"CONTROL", name + ", strength " + number(r.control.strength)
                                      + ", " + controlnet::sourcePhrase(r.control.image)
                                      + r.control.source
                                      + ((depth && !depth->bars) || (given && given->crop)
                                             ? ", cut to the image's shape" : "")});
    }
    if (r.upscale.enabled) {
        const std::string& name = !r.upscale.modelName.empty() ? r.upscale.modelName : r.upscale.model;
        rows.push_back({"UPSCALE", "\xc3\x97" + std::to_string(r.upscale.scale) + " to "
                                   + size(r.upscale.width, r.upscale.height)
                                   + (name.empty() ? "" : ", " + name)});
        if (!r.upscale.source.empty()) rows.push_back({"FROM", r.upscale.source});
    }
    if (r.detail.enabled) {
        const auto count = [](int n, const char* one) {
            return std::to_string(n) + " " + one + (n == 1 ? "" : "s");
        };
        std::string what;
        if (r.detail.faces > 0) what = count(r.detail.faces, "face");
        if (r.detail.hands > 0) what += (what.empty() ? "" : ", ") + count(r.detail.hands, "hand");
        rows.push_back({"DETAIL", what + " redrawn, strength " + number(r.detail.strength)});
        if (!r.detail.source.empty()) rows.push_back({"FROM", r.detail.source});
    }
    if (r.recolour.enabled) {
        rows.push_back({"COLOUR", "an area recoloured in #" + r.recolour.colour});
        if (!r.recolour.source.empty()) rows.push_back({"FROM", r.recolour.source});
    }

    return rows;
}

} // namespace gallery
