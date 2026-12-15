#include "GenerateFlags.hpp"

#include "BadCommandLine.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../import/ModelStore.hpp"
#include "../job/GenerationJobBuilder.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../models/ModelSelection.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../presets/PresetPlan.hpp"
#include "../prompt/PromptCardCounts.hpp"
#include "../prompt/PromptBoosters.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptParser.hpp"
#include "../sampling/SdSampler.hpp"
#include "../sd/core/RecordParams.hpp"
#include "../sd/core/SdModelConfig.hpp"
#include "../sd/core/SdNoise.hpp"   // randomSeed(): the seed of a run that gives none
#include "../upscale/UpscalePlan.hpp"

#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <variant>
#include <vector>

namespace headless {

// A record holds names, not paths, but a record is a file anyone can write
// (another tool's text, or a PNG edited by hand): a name with a separator, a
// drive or "..", joined to a folder with `/`, would leave the folder and load a
// file from elsewhere (audit X1). The window matches the names against its
// lists, so only the command line needs this. A ':' is refused too, so that
// "C:x" cannot name a drive on Windows.
std::optional<std::filesystem::path> inFolder(const std::filesystem::path& folder, const std::string& name) {
    if (name.empty() || name == "." || name == "..") return std::nullopt;
    if (name.find_first_of("/\\:") != std::string::npos) return std::nullopt;
    return folder / name;
}

// --from-image FILE: the generation data of an image made by the app, or
// the "parameters" text of another tool (otherTool set).
gallery::GenerationRecord readRecord(const char* file) {
    std::optional<gallery::GenerationRecord> record = gallery::readAnyRecord(std::filesystem::path(file));
    if (!record)
        throw BadCommandLine(std::string("--from-image: no generation data in ") + file);
    return *record;
}

// The folder of the model an image was made with: the record has its id only.
// An imported model is found in the registry; an image of a run with
// --model-dir has the name of that folder as id, looked for next to the
// imported ones.
std::optional<std::string> installedModelFolderOf(const gallery::GenerationRecord& record) {
    namespace fs = std::filesystem;
    const fs::path imported = model_store::modelsDir();
    try {
        const ImportedModelRegistry registry(model_store::registryPath());
        for (const auto& m : registry.list())
            if (m.id == record.modelId) return m.onnxPath.string();
    } catch (const std::exception&) {   // NOLINT(bugprone-empty-catch): no registry, or not readable; the folder is looked for below
    }
    std::error_code ec;
    if (const auto dir = inFolder(imported, record.modelId); dir && fs::is_directory(*dir, ec))
        return dir->string();
    return std::nullopt;
}

std::string modelFolderOf(const gallery::GenerationRecord& record) {
    if (auto dir = installedModelFolderOf(record)) return *dir;
    throw BadCommandLine("the model of the image (" + record.modelId
                                + ") is not installed: give --model or --model-dir");
}

// The model a command line names: --model ID, one of the app's list, or
// --model-dir DIR, a folder that need not be in it (its name then stands in
// for the id and the display name). Nothing when neither is given.
std::optional<ModelChoice> modelChoice(int argc, char** argv) {
    namespace fs = std::filesystem;
    requireAtMostOnce(argc, argv, "--model", "a run has one model");
    requireAtMostOnce(argc, argv, "--model-dir", "a run has one model");
    const char* id  = argValue(argc, argv, "--model");
    const char* dir = argValue(argc, argv, "--model-dir");
    if (id && dir) throw BadCommandLine("--model and --model-dir both name the model: give one of them");
    if (dir) {
        const std::string folder = fs::path(dir).filename().string();
        return ModelChoice{.dir = dir, .id = folder, .name = folder};
    }
    if (!id) return std::nullopt;
    return modelOfId(id, "--model");
}

// The model of the app's list with that id. Throws, in the name of `flag`,
// with the ids there are.
ModelChoice modelOfId(const std::string& id, const std::string& flag) {
    namespace fs = std::filesystem;
    const fs::path registryPath = model_store::registryPath();
    std::string known;
    try {
        const ImportedModelRegistry registry(registryPath);
        for (const auto& m : registry.list()) {
            if (m.id == id) return ModelChoice{.dir = m.onnxPath.string(), .id = m.id, .name = m.name.empty() ? m.id : m.name};
            known += (known.empty() ? "" : ", ") + m.id;
        }
    } catch (const std::exception& e) {
        throw BadCommandLine(flag + ": the model list cannot be read (" + registryPath.string()
                                    + "): " + e.what());
    }
    throw BadCommandLine(flag + ": no model with the id " + id + " (the ids: "
                                + (known.empty() ? "none" : known)
                                + "); a folder that is not in the list is given with --model-dir");
}

// --lora NAME (a file of the LoRA folder) or --lora-file FILE, with
// --lora-scale S: one LoRA, applied as given (a command does not consult the
// model's lora_compatible capability the way the GUI does). Without either,
// the LoRAs of `record`: it has the file names, looked for in the LoRA folder.
// One that is missing stops the run: without it the image would be another one.
// A file given by its path meets the rules of the LoRA list (lora_catalog::refusal):
// a checkpoint or a file over 2 GB would be read whole into memory as float32.
void addLoras(int argc, char** argv, const std::optional<gallery::GenerationRecord>& record,
              const std::filesystem::path& lorasDir, GenerationParams& p) {
    requireOneOf(argc, argv, "--lora", "--lora-file");
    requireAtMostOnce(argc, argv, "--lora-scale", "a run takes one LoRA");
    const char* name = argValue(argc, argv, "--lora");
    const char* file = argValue(argc, argv, "--lora-file");
    if (name || file) {
        LoraEntry lora;
        if (file) {
            if (const std::string why = lora_catalog::refusal(file); !why.empty())
                throw BadCommandLine(std::string("--lora-file ") + file + ": " + why);
        }
        lora.path = name ? loraNamed(lorasDir, name) : std::string(file);
        if (auto s = argValue(argc, argv, "--lora-scale")) lora.scale = floatOf("--lora-scale", s);
        p.loras.push_back(std::move(lora));
    } else if (record && !record->loras.empty()) {
        for (const auto& l : record->loras) {
            const auto path = inFolder(lorasDir, l.file);
            // Another tool may name a LoRA with its subfolder ("style/foo"):
            // not a file of the LoRA folder, left out as a missing one is.
            if (!path && record->otherTool.enabled) {
                std::cerr << "from-image: the image's LoRA " << l.file << " is not a file name: left out\n";
                continue;
            }
            if (!path)
                throw BadCommandLine("LoRA \"" + l.file + "\" of the image is not a file name"
                                            " (give --lora or --lora-file)");
            const std::string why = lora_catalog::refusal(*path);
            // Another tool's LoRA is a name it gave the file: the image is not
            // made again whatever is done, so one that is not here is said and left.
            if (why == lora_catalog::kNotFound && record->otherTool.enabled) {
                std::cerr << "from-image: the image's LoRA " << l.file << " is not in " << lorasDir.string()
                          << ": left out\n";
                continue;
            }
            if (why == lora_catalog::kNotFound)
                throw BadCommandLine("LoRA " + l.file + " of the image not found in "
                                            + lorasDir.string() + " (give --loras-dir, or --lora-file)");
            if (!why.empty())
                throw BadCommandLine("LoRA " + l.file + " of the image: " + why);
            p.loras.push_back({path->string(), l.scale});
        }
    }
}

// What a run without the image's own settings starts from: the steps and the
// CFG scale the settings have for the model, and its quality boosters added
// to the prompt, all as the window does (AppConfig, PromptBoosters.hpp). A
// flag wins over each. `notes` gets what was taken, for the log.
void applyModelSettings(int argc, char** argv, const Settings& settings, const std::string& modelId,
                        GenerationParams& p, std::vector<std::string>& notes) {
    if (!hasFlag(argc, argv, "--steps")) {
        p.numSteps = settings.config.stepsFor(modelId);
        notes.push_back("steps " + std::to_string(p.numSteps));
    }
    if (!hasFlag(argc, argv, "--guidance")) {
        p.guidanceScale = settings.config.guidanceFor(modelId);
        char text[32];
        std::snprintf(text, sizeof text, "guidance %g", static_cast<double>(p.guidanceScale));
        notes.emplace_back(text);
    }
}

// The model's quality boosters of the settings, added to --prompt as the
// window adds them; none with --no-boosters.
std::vector<std::string> boostersOf(int argc, char** argv, const Settings& settings, const std::string& modelId) {
    const ModelDefaults* defaults = settings.config.modelDefaults(modelId);
    return defaults && !hasFlag(argc, argv, "--no-boosters") ? defaults->qualityBoosters
                                                             : std::vector<std::string>{};
}

// The boosters added to --prompt, in the log's "Defaults" line.
void noteBoosters(const std::vector<std::string>& added, std::vector<std::string>& notes) {
    std::string list;
    for (const std::string& b : added) list += (list.empty() ? "" : ", ") + b;
    if (!list.empty()) notes.push_back("added to the prompt: " + list + " (--no-boosters leaves them out)");
}

// The prompts of detail (commandPrompts, HeadlessArgs.hpp): --prompt with the
// model's quality boosters, --neg, or the image's own strings. The model's
// type is read from its model.json only when --prompt is compiled.
CommandPrompts runPrompts(int argc, char** argv, const Settings& settings, const std::string& modelId,
                          const std::string& modelDir, const gallery::GenerationRecord* record,
                          std::vector<std::string>& notes) {
    const char* promptArg = argValue(argc, argv, "--prompt");
    const char* negArg    = argValue(argc, argv, "--neg");
    const ModelType type = promptArg ? sd::readModelConfig(modelDir).orThrow().type : ModelType::SD15;
    CommandPrompts prompts = commandPrompts(promptArg, negArg, boostersOf(argc, argv, settings, modelId), type, record);
    noteBoosters(prompts.added, notes);
    return prompts;
}

// The line of the log that says what a run was not given and took from the
// settings (the built-in values without a settings file).
std::string notesLine(const std::vector<std::string>& notes) {
    std::string line;
    for (const std::string& n : notes) line += (line.empty() ? "Defaults: " : "; ") + n;
    return line;
}

// The flags of generate (also those of one line of a sequence file). Nothing is loaded or generated; a bad flag throws
// BadCommandLine. `settings`: those of the run (of the sequence, for a
// line). `defaultOut`: the file written without --out; null when --out is required.
// The flags fill a jobbuilder::Request and build() applies the window's rules:
// what they change (an Edit has no hires pass and the size of its source, ...)
// is run as the window would run it and said as a warning, not refused.
GenerateRun parseGenerate(int argc, char** argv, const Settings& settings, const char* defaultOut) {
    // --from-image FILE: the settings of that image are the starting point of
    // the run, as Reuse does in the window; every flag below still applies and
    // wins. Without any other flag the run makes the same image again.
    std::optional<gallery::GenerationRecord> record;
    if (auto v = argValue(argc, argv, "--from-image")) record = readRecord(v);
    // --preset NAME: a preset of the window is the starting point, as picking
    // it in the menu (presets::planApply); every flag below still applies and
    // wins. The image's settings and a preset's are two starts: one of them.
    requireAtMostOnce(argc, argv, "--preset", "a run starts from one preset");
    requireAtMostOnce(argc, argv, "--presets", "the presets are one file");
    std::optional<Preset> preset;
    if (auto v = argValue(argc, argv, "--preset")) {
        if (record)
            throw BadCommandLine("--preset and --from-image both give the run its start: give one of them");
        preset = presetNamed(argValue(argc, argv, "--presets", platform::appPath("presets.json").c_str()), v);
    } else if (hasFlag(argc, argv, "--presets")) {
        throw BadCommandLine("--presets names the file --preset is looked for in: there is no --preset");
    }

    std::optional<ModelChoice> modelArg = modelChoice(argc, argv);
    // The preset's model, unless the command names one. The window keeps the
    // model it has when the preset's is gone; a command has none to keep.
    if (preset && !modelArg) {
        if (preset->modelId.empty())
            throw BadCommandLine("--preset: the preset names no model: give --model or --model-dir");
        modelArg = modelOfId(preset->modelId, "--preset (the preset's model)");
    }
    const char* promptArg = argValue(argc, argv, "--prompt");
    const char* negArg    = argValue(argc, argv, "--neg");
    // Another tool's text names its model as that tool calls it: which model
    // of the app it is, only the command says.
    if (record && record->otherTool.enabled && !modelArg)
        throw BadCommandLine(std::string("--from-image: ") + argValue(argc, argv, "--from-image")
                                    + " was made by another tool, its model is a name only ("
                                    + (record->modelName.empty() ? std::string("none given") : record->modelName)
                                    + "): give --model or --model-dir");
    // The record's compiled strings are the ones the text encoders were given.
    const std::string model  = modelArg  ? modelArg->dir : record ? modelFolderOf(*record) : "models";
    const std::string modelId = modelArg ? modelArg->id : std::filesystem::path(model).filename().string();
    std::vector<std::string> notes;
    // The model's type and capabilities, which build()'s rules read; a broken
    // model.json stops the run here, before anything is loaded.
    const sd::ModelConfig modelConfig = sd::readModelConfig(model).orThrow();
    const char* out = outputArg(argc, argv, defaultOut);
    if (!out) throw BadCommandLine("generate needs --out");

    // seed must be explicit for a golden run — the default -1 would be random.
    // With --from-image, "+N" counts from the image's seed.
    GenerationParams p;
    const std::filesystem::path controlnetsDir =
        folderOf(argc, argv, "--controlnets-dir", settings.config.controlnetDir);
    p.control.detectorDir = folderOf(argc, argv, "--detectors-dir", settings.config.detectorDir).string();
    // The preset planned against what is installed, on the model of the run:
    // its size is fitted to that model's family, and what it cannot restore
    // (a ControlNet, its image, a detector) is said as a warning.
    std::optional<presets::ApplyPlan> plan;
    if (preset) {
        Preset onModel = *preset;
        onModel.modelId = modelId;
        presets::Installed installed;
        installed.models        = {models::Entry{modelId, modelArg->name, model, modelConfig.type,
                                                 {modelConfig.vaeEncoderAvailable, modelConfig.loraCompatible,
                                                  modelConfig.hiresCapable, modelConfig.pixelHiresCapable}}};
        installed.currentFamily = modelConfig.type;
        installed.controlNets   = controlnet::scan(controlnetsDir);
        for (const auto& d : detect::scan(p.control.detectorDir).detectors)
            (d.task == detect::Task::Pose ? installed.poseDetectorIds : installed.depthDetectorIds).push_back(d.id);
        plan = presets::planApply(onModel, installed);
    }
    if (record) {
        sd::applyRecord(*record, p);
    } else if (plan) {
        p.numSteps      = plan->steps;
        p.guidanceScale = plan->cfg;
        p.sampler       = plan->sampler;
        p.schedule      = plan->schedule;
        if (plan->width > 0 && plan->height > 0) {
            p.width  = plan->width;
            p.height = plan->height;
        }
        // The CONTROLNET card as the preset has it; the flags below change it.
        if (plan->control) {
            p.control.modelDir  = controlnetNamed(controlnetsDir, plan->control->id);
            p.control.imagePath = plan->control->image;
            p.control.image     = controlnet::imageSpec(*plan->control);
            p.control.strength  = plan->control->strength;
        }
    } else {
        applyModelSettings(argc, argv, settings, modelId, p, notes);
    }
    if (record && !record->otherTool.sampler.empty() && !hasFlag(argc, argv, "--sampler"))
        std::cerr << "from-image: the image's sampler " << record->otherTool.sampler << " is not in the app: "
                  << sd::samplerLabel(p.sampler, p.schedule) << " is used (--sampler and --schedule choose)\n";
    if (auto v = argValue(argc, argv, "--seed"))
        p.seed = resolveSeed(v, record ? std::optional<std::int64_t>(record->seed) : std::nullopt);
    if (auto v = argValue(argc, argv, "--steps"))       p.numSteps      = intOf("--steps", v, 1);
    if (auto v = argValue(argc, argv, "--sampler"))     p.sampler       = samplerOf(v);
    if (auto v = argValue(argc, argv, "--schedule"))    p.schedule      = scheduleOf(v);
    if (auto v = argValue(argc, argv, "--images"))      p.numImages     = intOf("--images", v, 1);
    // With --images above 1: the images also side by side in "<out>_sheet.png".
    if (hasFlag(argc, argv, "--contact-sheet"))         p.contactSheet  = true;
    if (auto v = argValue(argc, argv, "--guidance"))    p.guidanceScale = floatOf("--guidance", v);
    if (auto v = argValue(argc, argv, "--cfg-rescale")) p.cfgRescale    = floatOf("--cfg-rescale", v);
    if (auto v = argValue(argc, argv, "--width"))       p.width         = intOf("--width", v, 1);
    if (auto v = argValue(argc, argv, "--height"))      p.height        = intOf("--height", v, 1);
    if (auto v = argValue(argc, argv, "--init"))        p.initImagePath = v;
    if (auto v = argValue(argc, argv, "--strength"))    p.strength      = floatOf("--strength", v);
    // Inpainting: a grey image, white = regenerate. Needs --init.
    if (auto v = argValue(argc, argv, "--mask"))        p.maskPath      = v;
    // What the painted area starts from: the source (default), the colours
    // around it, a plain colour or noise.
    if (auto v = argValue(argc, argv, "--mask-fill")) {
        const MaskFillChoice choice = maskFillOf(v);
        p.maskFill       = choice.fill;
        p.maskFillColour = choice.colour;
    }
    // The soft edge around the painted area, in pixels at the size of the run
    // (by the size without it: 8 px at 512, 16 px at 1024).
    if (auto v = argValue(argc, argv, "--mask-feather")) p.maskFeather = maskFeatherOf(v);
    // Outpainting: the source extended, the added band drawn by the run
    // ("left=256,right=128"). Needs --init.
    if (auto v = argValue(argc, argv, "--extend"))       p.extend      = extendOf(v);
    // A prompt per region: --region
    // "left,top,right,bottom:text", once per region; each is run with its text
    // followed by --prompt. --region-base W: the weight of --prompt alone over
    // the whole image.
    // With --from-image: the regions given take the place of all the image's.
    // A region's text is compiled as the window compiles the REGIONS card's.
    {
        std::vector<region::Region> given;
        for (const std::string& v : argValues(argc, argv, {"--region"})) {
            region::Region r = regionOf(v);
            r.text = PromptCompiler::compile(PromptParser::parse(r.text), modelConfig.type);
            given.push_back(std::move(r));
        }
        if (argCount(argc, argv, "--region") != static_cast<int>(given.size()))
            throw BadCommandLine("--region: one region per flag (--region A --region B)");
        if (!given.empty()) p.regions = std::move(given);
    }
    if (auto v = argValue(argc, argv, "--region-base")) {
        if (p.regions.empty()) throw BadCommandLine("--region-base: there is no --region");
        p.regionBase = regionBaseOf(v);
    }
    checkRegions(p.regions, p.regionBase);

    addLoras(argc, argv, record, folderOf(argc, argv, "--loras-dir", settings.config.loraBaseDir), p);

    // An image made from another one: that file is recorded by name only, and
    // the mask of an inpainting run not at all.
    if (record && record->img2img.enabled) {
        if (p.initImagePath.empty())
            throw BadCommandLine("--from-image: the image was made from "
                                        + (record->img2img.source.empty() ? std::string("another image, not named")
                                                                          : record->img2img.source)
                                        + ": give it with --init");
        if (record->img2img.inpaint && p.maskPath.empty() && !record->img2img.extend.any())
            std::cerr << "from-image: the image was an inpainting run and its mask is not recorded: "
                         "without --mask the whole image is regenerated\n";
    }
    if (record && record->upscale.enabled)
        std::cerr << "from-image: the image is an upscale of " << record->upscale.source
                  << ": the run makes that source image again, not the upscale\n";
    // A mask and an extension belong to an Edit: build() would drop them.
    if (p.initImagePath.empty() && !p.maskPath.empty())
        throw BadCommandLine("--mask needs --init: the image the mask is painted on");
    if (p.initImagePath.empty() && p.extend.any())
        throw BadCommandLine("--extend needs --init: the image to extend");

    // Hires-fix flags (SD1.5 + dynamic-spatial SDXL; no-ops on non-hires-capable models).
    // ControlNet: one of the ControlNet folder by its name (--controlnet), or
    // an exported ControlNet folder (--controlnet-dir), and its control image (for
    // canny, the edges: white on black). --control-canny: the image is a
    // photo, its edges are detected first.
    if (hasFlag(argc, argv, "--control-canny") && !std::holds_alternative<controlnet::CannyEdges>(p.control.image))
        p.control.image = controlnet::CannyEdges{};
    // The thresholds mean something only when the edges are detected.
    if (auto* canny = std::get_if<controlnet::CannyEdges>(&p.control.image)) {
        if (auto v = argValue(argc, argv, "--canny-low"))  canny->low  = intOf("--canny-low", v);
        if (auto v = argValue(argc, argv, "--canny-high")) canny->high = intOf("--canny-high", v);
    }
    // --control-pose: the image is a photo of people, their pose is detected
    // and drawn first. --control-pose-hands: with the hands. --detector ID:
    // which pose detector (the first installed without it). --detectors-dir:
    // where the detectors are (the folder of the settings without it).
    if (hasFlag(argc, argv, "--control-pose") && !std::holds_alternative<controlnet::PoseOf>(p.control.image))
        p.control.image = controlnet::PoseOf{};
    if (auto* pose = std::get_if<controlnet::PoseOf>(&p.control.image)) {
        if (hasFlag(argc, argv, "--control-pose-hands")) pose->hands = true;
        if (auto v = argValue(argc, argv, "--detector")) pose->detector = v;
    }
    // --control-depth: the image is a photo, its depth is estimated first.
    // --detector ID and --detectors-dir as for a pose.
    if (hasFlag(argc, argv, "--control-depth") && !std::holds_alternative<controlnet::DepthOf>(p.control.image))
        p.control.image = controlnet::DepthOf{};
    if (auto* depth = std::get_if<controlnet::DepthOf>(&p.control.image)) {
        if (auto v = argValue(argc, argv, "--detector")) depth->detector = v;
    }
    requireOneOf(argc, argv, "--controlnet", "--controlnet-dir");
    const bool controlNetGiven = hasFlag(argc, argv, "--controlnet") || hasFlag(argc, argv, "--controlnet-dir");
    if (auto v = argValue(argc, argv, "--controlnet"))       p.control.modelDir  = controlnetNamed(controlnetsDir, v);
    if (auto v = argValue(argc, argv, "--controlnet-dir"))   p.control.modelDir  = v;
    if (auto v = argValue(argc, argv, "--control-image"))    p.control.imagePath = v;
    if (auto v = argValue(argc, argv, "--control-strength")) p.control.strength  = floatOf("--control-strength", v);
    // A control image given as it is to a depth ControlNet is cut to the run's
    // shape (no bars). Not for the ControlNet run of --from-image: that image
    // says how it was made, with bars before 2026-12-08.
    // Nor for a preset's own ControlNet: the card says how its image is read.
    if (!(record && record->control.enabled) && !(plan && plan->control && !controlNetGiven)
        && !p.control.modelDir.empty())
        p.control.image = controlnet::givenFor(
            controlnet::readsFromName(std::filesystem::path(p.control.modelDir).filename().string()), p.control.image);
    // --from-image of an image made with a ControlNet: the ControlNet is looked
    // for by its id in the app's ControlNet folder; its image has to be given.
    if (record && record->control.enabled) {
        if (p.control.modelDir.empty()) {
            const auto named = inFolder(controlnetsDir, record->control.model);
            if (!named)
                throw BadCommandLine("--from-image: the image's ControlNet \"" + record->control.model
                                            + "\" is not a folder name: give --controlnet-dir");
            const auto& dir = *named;
            std::error_code ec;
            if (!std::filesystem::is_directory(dir, ec))
                throw BadCommandLine("--from-image: ControlNet " + record->control.model
                                            + " not found in " + dir.parent_path().string()
                                            + ": give --controlnet-dir, or --controlnets-dir");
            p.control.modelDir = dir.string();
        }
        if (p.control.imagePath.empty())
            throw BadCommandLine("--from-image: the image followed " + record->control.source
                                        + ": give it with --control-image");
    }
    if (hasFlag(argc, argv, "--hires"))                    p.hires.enabled  = true;
    if (hasFlag(argc, argv, "--no-hires"))                 p.hires.enabled  = false;
    if (auto v = argValue(argc, argv, "--hires-scale"))    p.hires.scale    = floatOf("--hires-scale", v);
    if (auto v = argValue(argc, argv, "--hires-strength")) p.hires.strength = floatOf("--hires-strength", v);
    if (auto v = argValue(argc, argv, "--hires-steps"))    p.hires.steps    = intOf("--hires-steps", v);
    if (auto v = argValue(argc, argv, "--hires-mode")) p.hires.mode = hiresModeOf(v);   // pixel without it
    // Upscaler mode: --hires-upscaler ID (default: the one chosen in the window),
    // --hires-upscaler-cpu to run it on the CPU.
    if (p.hires.mode == UpscaleMode::Upscaler) {
        // With --from-image: the upscaler of the image, unless another is given.
        const std::string recorded = record && record->hires.enabled ? record->hires.upscaler : std::string();
        const char* id = argValue(argc, argv, "--hires-upscaler", recorded.c_str());
        const auto list = upscale::scan(folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir));
        const upscale::UpscalerInfo* chosen = upscale::select(list, *id ? id : settings.config.upscalerId);
        if (!chosen || (*id && chosen->id != id))
            throw BadCommandLine("--hires-mode upscaler: no such upscaler");
        p.hires.upscaler      = *chosen;
        p.hires.upscalerOnCpu = hasFlag(argc, argv, "--hires-upscaler-cpu");
    }
    // --then-upscale ID: found here, so that an unknown id stops the run
    // before anything is loaded, not after the image is made (audit H3).
    std::optional<upscale::UpscalerInfo> thenUpscale;
    if (auto id = argValue(argc, argv, "--then-upscale")) {
        const auto list = upscale::scan(folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir));
        const upscale::UpscalerInfo* chosen = upscale::select(list, id);
        if (!chosen || chosen->id != id) {
            std::string known;
            for (const auto& u : list) known += (known.empty() ? "" : ", ") + u.id;
            throw BadCommandLine(std::string("--then-upscale: no upscaler with the id ") + id + " (the ids: "
                                        + (known.empty() ? "none" : known) + ")");
        }
        thenUpscale = *chosen;
    }

    // The job, built by jobbuilder::build() as the window's is.
    jobbuilder::Request request;
    // --prompt is what was typed: compiled with the model's quality boosters as
    // the window does. A prompt not given again is the image's own string, as
    // the text encoders were given it; the image's data then keeps the prompt
    // as typed when neither is given again.
    const std::vector<std::string> boosters = boostersOf(argc, argv, settings, modelId);
    const bool samePrompt = record && !promptArg && !negArg;
    const std::string recordedPositive = record ? record->compiledPrompt : std::string();
    const std::string recordedNegative = record ? record->compiledNegative : std::string();
    request.typedPrompt = samePrompt ? record->prompt
                                     : PromptParser::parse(promptArg ? promptArg : recordedPositive,
                                                           negArg ? negArg : recordedNegative);
    if (plan) {
        // The preset's prompt is a typed one, in its form (Classic or Blocks):
        // --prompt takes the place of its positive side, --neg of its negative
        // one, and the model's boosters are added as the window adds them.
        Prompt typed = plan->prompt;
        if (promptArg) {
            Prompt given   = PromptParser::parse(promptArg, "");
            typed.subject  = std::move(given.subject);
            typed.positive = std::move(given.positive);
            typed.blocks   = std::move(given.blocks);
        }
        if (negArg) typed.negative = PromptParser::parse("", negArg).negative;
        request.typedPrompt = std::move(typed);
        request.boosters    = boosters;
        noteBoosters(boostersToAdd(request.typedPrompt, boosters), notes);
        // The REGIONS card of the preset, unless regions are given.
        if (plan->regions && p.regions.empty()) {
            request.regionsOn  = true;
            request.regionCard = prompt::compiledCard(*plan->regions, modelConfig.type);
        }
    } else if (promptArg) {
        request.boosters = boosters;
        noteBoosters(boostersToAdd(PromptParser::parse(promptArg), boosters), notes);
    } else {
        request.givenPrompt = recordedPositive;
    }
    if (!negArg && !plan) request.givenNegative = recordedNegative;
    request.outputPath   = out;
    request.modelDir     = model;
    // With --model, the model's id and name; else the model's folder name
    // stands in for both.
    request.modelId      = modelId;
    request.modelName    = modelArg ? modelArg->name : std::filesystem::path(model).filename().string();
    request.modelType    = modelConfig.type;
    request.capabilities = {modelConfig.vaeEncoderAvailable, modelConfig.loraCompatible,
                            modelConfig.hiresCapable, modelConfig.pixelHiresCapable};
    // A LoRA is applied as given, whatever the model's capability says (addLoras).
    request.loras            = std::move(p.loras);
    request.lorasAsGiven     = true;
    request.control          = p.control;
    request.detectorDir      = p.control.detectorDir;
    request.givenRegions     = std::move(p.regions);
    request.givenRegionBase  = p.regionBase;
    request.maskPath         = p.maskPath;
    // The seed resolved above (of the image, --seed); without one a seed is
    // drawn, and said.
    request.seedLocked = p.seed >= 0;
    request.seedText   = std::to_string(p.seed);
    request.freshSeed  = sd::randomSeed();
    if (p.hires.mode == UpscaleMode::Upscaler) {
        request.hiresUpscaler = &p.hires.upscaler;
        request.upscalerOnCpu = p.hires.upscalerOnCpu;
    }
    // The PNG carries its generation data, as an image made in the app does
    // (gallery/ImageMetadata.hpp). --no-generation-data leaves it out: the
    // golden harness passes it, its files are compared byte for byte with
    // goldens that have none.
    request.generationData = !hasFlag(argc, argv, "--no-generation-data");
    request.panel = p;
    jobbuilder::Built built = jobbuilder::build(request);
    if (built.seed.drawn) notes.push_back("seed " + std::to_string(built.seed.value) + " drawn");

    // Cancel-restore harness hook: cancel after N cumulative denoise steps.
    std::optional<int> cancelAfter;
    if (auto v = argValue(argc, argv, "--debug-cancel-after-steps")) cancelAfter = intOf("--debug-cancel-after-steps", v);

    GenerateRun run;
    run.job         = std::move(built.job);
    run.cancelAfter = cancelAfter;
    run.gpuErrorExit = hasFlag(argc, argv, "--debug-gpu-error-exit");
    run.ortProfile   = argValue(argc, argv, "--debug-ort-profile", "");
    run.notes       = std::move(notes);
    run.changed     = std::move(built.changed);
    // What the preset could not restore, in planApply's words.
    if (plan) run.changed.insert(run.changed.begin(), plan->notes.begin(), plan->notes.end());
    run.thenUpscale = std::move(thenUpscale);
    // Debug: the latent the image is decoded from and the text conditioning,
    // as NumPy files (DebugDumps, GenerationParams.hpp).
    run.job.params.debug.latentPath = argValue(argc, argv, "--debug-save-latent", "");
    run.job.params.debug.condPath   = argValue(argc, argv, "--debug-save-cond", "");
    if (preset)
        run.fromImageNote = "preset: settings of " + preset->name + " (" + preset->id + ")";
    if (record)
        run.fromImageNote = std::string("from-image: settings of ") + argValue(argc, argv, "--from-image")
                          + " (seed " + std::to_string(record->seed) + ")";
    return run;
}

} // namespace headless
