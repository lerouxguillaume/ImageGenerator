#include "../import/SafetensorsInspector.hpp"
#include "../gallery/OutputGallery.hpp"
#include "../gallery/RecordHistory.hpp"
#include "ImageGeneratorController.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../llm/EnhancementApply.hpp"
#include "GenerationJobBuilder.hpp"
#include "../sd/RecordParams.hpp"   // applyRecord(): the settings of a run from an image's data
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/FileDialogs.hpp"
#include "../sd/SdNoise.hpp"
#include "../enum/enums.hpp"
#include "../presets/PresetManager.hpp"
#include "../prompt/PromptBoosters.hpp"
#include "../prompt/PromptParser.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptChunks.hpp"
#include "../prompt/PromptMerge.hpp"
#include "../prompt/PromptTokenCount.hpp"
#include "../sd/ControlImage.hpp"
#include "../sd/SdLoader.hpp"   // resourceDir()
#include "../sd/SdPipeline.hpp"
#include "../sd/SdSampler.hpp"
#include "../ui/Thumbnail.hpp"
#include <SFML/Window/Clipboard.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <thread>
#include <utility>

// ── Helpers ───────────────────────────────────────────────────────────────────

// Resolved once: the executable does not move while it runs, and this is asked
// for by the watch of the model list.
static const std::filesystem::path& importedRegistryPath() {
    static const std::filesystem::path path = platform::executableDir() / "models" / "imported" / "registry.json";
    return path;
}

// The output folder, absolute (gallery::absoluteOutputDir says why). What the
// user typed stays in config.outputDir, for the settings window and messages.
static std::string outputDirOf(const AppConfig& config) {
    return gallery::absoluteOutputDir(config.outputDir, platform::executableDir());
}

static ModelType modelTypeFromArch(const std::string& arch) {
    return arch == "sdxl" ? ModelType::SDXL : ModelType::SD15;
}

// A size that came with another model (a change of model by hand, a preset,
// Reuse): one of the other family's named sizes becomes this family's, and a
// size without a name follows imagesize::fitFamily. `from`: the family of the
// model of before, when the change was made by hand.
static void fitSizeToModel(SettingsPanel& sp, std::optional<ModelType> from = std::nullopt) {
    auto& gp = sp.generationParams;
    const imagesize::Size s = imagesize::fitFamily({gp.width, gp.height}, sp.currentModelType(), from);
    gp.width  = s.w;
    gp.height = s.h;
}

static GenerationSettings buildGenerationSettings(const ImageGeneratorView& view) {
    const auto& sp = view.settingsPanel;
    GenerationSettings gs;
    gs.dsl     = sp.promptDsl();
    const auto* selected = sp.currentModel();
    gs.modelId = selected ? selected->id : std::string{};
    gs.steps   = sp.generationParams.numSteps;
    gs.cfg     = sp.generationParams.guidanceScale;
    gs.sampler  = sp.generationParams.sampler;
    gs.schedule = sp.generationParams.schedule;
    gs.width   = sp.generationParams.width;
    gs.height  = sp.generationParams.height;
    // The CONTROLNET card, only when it is on with an image.
    if (sp.controlActive()) gs.control = {true, sp.controlCardSettings()};
    // The REGIONS card, only when it is on with a text.
    if (sp.regionsActive()) gs.regions = {true, sp.regionCard()};
    gs.presetId = sp.activePresetId;
    return gs;
}

// The REGIONS card with its texts as the text encoder gets them: each one
// parsed and compiled like the prompt (weights written one way).
static region::Card compiledRegionCard(const SettingsPanel& sp, ModelType type) {
    region::Card card = sp.regionCard();
    for (std::string& text : card.texts) text = PromptCompiler::compile(PromptParser::parse(text), type);
    return card;
}


static std::vector<ResultPanel::GalleryItem> buildGalleryItems(
    const std::vector<gallery::ImageEntry>& entries) {
    std::vector<ResultPanel::GalleryItem> gallery;
    gallery.reserve(entries.size());
    for (const auto& entry : entries)
        gallery.push_back({entry.path, entry.filename, nullptr, -1.f, entry.modified});
    return gallery;
}

// Runs on a thumbnail worker thread. An unreadable file gives an empty image.
static sf::Image loadThumbnail(const std::string& path) {
    return ui::loadThumbnail(path, 92);
}

// Each worker holds one full-size decoded image at a time, so the count bounds
// the transient memory as well as the CPU taken from the render thread.
unsigned ImageGeneratorController::thumbWorkerCount() {
    const unsigned hw = std::thread::hardware_concurrency();
    return std::clamp(hw > 1 ? hw - 1 : 1u, 1u, 4u);
}

static void clearSelectedGalleryImage(ResultPanel& rp) {
    rp.resultLoaded = false;
    rp.resultPending = false;
    rp.displayedImagePath.clear();
    rp.validationChips.clear();
    rp.infoRows.clear();
    rp.reuseNote.clear();
}

// ── Model defaults ────────────────────────────────────────────────────────────

void ImageGeneratorController::applyModelDefaults(ImageGeneratorView& view, bool applyPromptDefaults) {
    auto& sp = view.settingsPanel;
    const ModelDefaults* md = nullptr;
    if (const auto* selected = sp.currentModel()) {
        const auto it = config.modelConfigs.find(selected->id);
        if (it != config.modelConfigs.end()) md = &it->second;
    }

    // Prompt fields are seeded from the model's defaults only on first open.
    // A model change (or a registry repopulation after an import) must never
    // discard in-progress prompt/negative text, so leave them untouched here.
    if (applyPromptDefaults) {
        // In Blocks the default prompt goes to the first block.
        sp.setPositiveKeepingForm((md && !md->positivePrompt.empty()) ? md->positivePrompt : std::string{});
        sp.negativeArea.setText((md && !md->negativePrompt.empty()) ? md->negativePrompt : std::string{});
        sp.clearPromptFocus();
        (sp.blocksMode ? sp.blockAreas[0] : sp.positiveArea).setActive(true);
    }

    // The same rule as a command without --steps or --guidance (AppConfig).
    const std::string modelId = sp.currentModel() ? sp.currentModel()->id : std::string();
    sp.generationParams.numSteps      = config.stepsFor(modelId);
    sp.generationParams.guidanceScale = config.guidanceFor(modelId);
}

// ── LLM async load ────────────────────────────────────────────────────────────

void ImageGeneratorController::startLlmLoad(const std::string& modelDir) {
    if (llmLoadFuture.valid()) {
        // Never assigned over: see llmNextDir_.
        llmNextDir_ = modelDir;
        return;
    }
    if (modelDir.empty()) return;
    llmLoadFuture = std::async(std::launch::async,
        [modelDir]() -> std::unique_ptr<IPromptEnhancer> {
            return PromptEnhancerFactory::create(true, platform::appPath(modelDir));
        });
}

// Frees the LLM before a generation. The enhancer keeps about 3.2 GB of VRAM;
// SDXL alone peaks at 11.9 of 12 GB, so with both resident the UNet spilled
// into shared memory and ran 20x slower (7.0 s/step against 0.37, QA pass 4).
// The model is reloaded by the next Enhance (a few seconds). An enhancement
// still running holds its own reference, so it is stopped here (it returns
// within one token) and its answer is dropped when collected in update(): left
// to finish, it kept the LLM next to SDXL for 30 s at 1.5 s/step and then
// changed a prompt the run had already read (QA pass 5, D5).
void ImageGeneratorController::parkLlm() {
    if (enhancementFuture_.valid() && enhanceStop_.source.request_stop())
        Logger::info("Enhancement stopped: a generation was started");
    if (!enhancer->isAvailable()) return;
    enhancer   = std::make_shared<NullPromptEnhancer>();
    llmParked_ = true;
    Logger::info("LLM unloaded for the generation (reloaded on the next Enhance)");
}

bool ImageGeneratorController::giveBackModels(ImageGeneratorView& view) {
    if (generationThread_.joinable() && !view.resultPanel.generationDone.load()) return false;
    parkLlm();
    // After a failed inference call, freeing the sessions can throw from inside
    // ONNX Runtime where nothing catches it (see main()): the model is left.
    if (sd::inferenceFailureSeen()) {
        Logger::info("The image model is not unloaded for the training: a GPU error was seen in this session");
        return true;
    }
    if (!sd::noModelLoaded()) {
        sd::withLoadedModelsReleased([] {});
        Logger::info("Image model unloaded for a LoRA training (loaded again by the next generation)");
    }
    return true;
}

train::SheetBasis ImageGeneratorController::sheetBasis(ImageGeneratorView& view, const std::string& modelId) {
    auto& sp = view.settingsPanel;
    sp.commitSizeFields();   // a size still being typed is read now, as before a generation
    train::SheetBasis basis;
    basis.panel = sp.generationParams;
    // The screen's model: none when the screen was never opened (its list is
    // filled at its first update).
    if (const auto* selected = sp.currentModel()) {
        basis.sameModel   = selected->id == modelId;
        basis.panelSdxl   = selected->type == ModelType::SDXL;
        basis.screenModel = selected->displayName;
    }
    if (const auto it = config.modelConfigs.find(modelId); it != config.modelConfigs.end())
        basis.defaults = &it->second;
    basis.globalSteps    = config.defaultNumSteps;
    basis.globalGuidance = config.defaultGuidanceScale;
    basis.negative       = sp.negativeArea.getText();
    return basis;
}

void ImageGeneratorController::tryLora(const std::string& modelId, const std::string& loraFile,
                                       const std::string& trigger) {
    pendingTry_ = PendingTry{modelId, loraFile, trigger};
    lorasDirty  = true;   // the file may be seconds old
}

// ── Settings helpers ──────────────────────────────────────────────────────────

void ImageGeneratorController::openSettings(ImageGeneratorView& view) {
    auto& m = view.settingsModal;
    m.outputDirField.setText(config.outputDir);
    m.llmModelDirField.setText(config.promptEnhancer.modelDir);
    m.loraDirField.setText(config.loraBaseDir);
    m.upscalerDirField.setText(config.upscalerDir);
    m.settingsOutputDirActive     = true;
    m.settingsLlmModelDirActive   = false;
    m.settingsLoraDirActive       = false;
    m.settingsUpscalerDirActive   = false;
    m.saveRequested               = false;
    m.cancelRequested             = false;
    m.browseTarget                = SettingsModal::BrowseTarget::None;
    m.llmLoading                  = view.llmBar.llmLoading;
    m.gpuLine                     = gpu::describe(gpuMemory_.latest());
    m.envClick                    = SettingsModal::EnvClick::None;
    envConfirming_                = false;
    pythonEnvSwitch_.refresh();   // what the environment's files say now
    view.showSettings             = true;
}

// The row of the Python packages (light / CUDA): what it says and which
// buttons it has come from pyenv::switchRow, from the change that is running
// and from what the environment's files said at the last refresh.
void ImageGeneratorController::syncEnvRow(SettingsModal& m) {
    m.envRowShown = pyenv::cudaStateOffered(gpuMemory_.latest().detected);
    if (!m.envRowShown) return;
    envRow_ = pyenv::switchRow(pythonEnvSwitch_.state(), pythonEnvSwitch_.target(),
                               pythonEnvSwitch_.lastLine(), pythonEnvSwitch_.situation(),
                               envConfirming_);
    m.envText      = envRow_.text;
    m.envNote      = envRow_.note;
    m.envPrimary   = envRow_.primary;
    m.envSecondary = envRow_.secondary;
}

void ImageGeneratorController::applyEnvRowAction(pyenv::RowAction action) {
    switch (action) {
        case pyenv::RowAction::AskCuda: envConfirming_ = true;  break;
        case pyenv::RowAction::Dismiss: envConfirming_ = false; break;
        case pyenv::RowAction::ToCuda:
            envConfirming_ = false;
            Logger::info("Settings: Python packages, change to CUDA asked");
            pythonEnvSwitch_.start(pyenv::State::Cuda);
            break;
        case pyenv::RowAction::ToLight:
            Logger::info("Settings: Python packages, change to light asked");
            pythonEnvSwitch_.start(pyenv::State::Light);
            break;
        case pyenv::RowAction::Cancel:
            Logger::info("Settings: Python packages, change cancelled");
            pythonEnvSwitch_.cancel();
            break;
        case pyenv::RowAction::None: break;
    }
}

void ImageGeneratorController::saveSettings(ImageGeneratorView& view) {
    auto& m = view.settingsModal;
    const std::string previousOutputDir = config.outputDir;
    config.outputDir                = m.outputDirField.text();
    config.loraBaseDir              = m.loraDirField.text();
    // The upscalers are read again with the LoRAs (lorasDirty below).
    config.upscalerDir              = m.upscalerDirField.text();

    const std::string newLlmDir  = m.llmModelDirField.text();
    const bool llmDirChanged     = (newLlmDir != config.promptEnhancer.modelDir);
    config.promptEnhancer.modelDir  = newLlmDir;
    config.promptEnhancer.enabled   = !newLlmDir.empty();
    config.save(platform::appPath("config.json"));

    view.showSettings = false;

    // modelsDirty triggers a full model-list repopulation in update()
    // (which clears the list and resets selectedModelIdx), so no manual reset here.
    modelsDirty = true;
    lorasDirty  = true;

    if (llmDirChanged) {
        enhancer = std::make_shared<NullPromptEnhancer>();
        llmParked_        = false;
        enhanceAfterLoad_ = false;
        view.llmBar.promptEnhancerAvailable = false;
        startLlmLoad(newLlmDir);   // an empty folder cancels a load that is waiting
    }
    if (config.outputDir != previousOutputDir) {
        galleryRead_ = false;   // another folder: its newest image is shown
        refreshGallery(view);
    }
}

// ── Prompt helpers ────────────────────────────────────────────────────────────

// The answers to the question "the hires upscaler may not fit on the card"
// (asked in launchGeneration, read in handleEvent).
enum HiresUpscalerAnswer : int { kHiresOnCpu, kHiresAsPixel, kHiresCancel };

// The CLIP tokenizer, for the token count of the PROMPT card and the packing of
// blocks into chunks. Its files are read once, at the first use; nullptr when
// they cannot be read (logged once).
const ClipTokenizer* ImageGeneratorController::promptTokenizer() {
    if (!promptTokenizer_ && !promptTokenizerFailed_) {
        try {
            const auto modelsDir = sd::resourceDir() / "models";
            promptTokenizer_ = std::make_unique<ClipTokenizer>(
                (modelsDir / "vocab.json").string(), (modelsDir / "merges.txt").string());
        } catch (const std::exception& ex) {
            promptTokenizerFailed_ = true;
            Logger::error(std::string("Prompt token count unavailable: ") + ex.what());
        }
    }
    return promptTokenizer_.get();
}

// The positive string given to the text encoder: `typed` with the model's
// quality boosters. A prompt in blocks that needs more than one chunk gets
// BREAK between blocks (prompt_chunks::compileBlocks), so that a block is not
// cut in two where whole blocks fit.
std::string ImageGeneratorController::compilePositive(const Prompt& typed, const ModelDefaults* defaults) {
    Prompt boosted = typed;
    if (defaults) injectBoosters(boosted, defaults->qualityBoosters);
    const ClipTokenizer* tok = promptTokenizer();
    if (!tok || !prompt_blocks::valid(typed))
        return PromptCompiler::compile(boosted, cachedModelType_);
    const std::vector<Token> extra(boosted.positive.begin()
                                       + static_cast<std::ptrdiff_t>(typed.positive.size()),
                                   boosted.positive.end());
    return prompt_chunks::compileBlocks(*tok, typed, extra, cachedModelType_);
}

// ── Generation ────────────────────────────────────────────────────────────────

void ImageGeneratorController::launchGeneration(ImageGeneratorView& view, HiresUpscalerRoute route) {
    auto& sp = view.settingsPanel;
    auto& rp = view.resultPanel;

    // One pipeline at a time. The previous thread is still alive (running, or
    // winding down after a cancel) until update() joins it; starting another now
    // would have two pipelines sharing ModelManager — whose one-resident eviction
    // would free the sessions the first is still using. The Generate button is
    // drawn disabled in this state (see sp.generateBusy), this is the hard gate.
    if (generationThread_.joinable()) return;
    rp.detailing = false;
    rp.generationErrorTitle = ResultPanel::kFailedTitle;

    // The model's entry, taken once: its folder, id, name and capabilities.
    const SettingsPanel::ModelEntry* selected = sp.currentModel();
    if (!selected || selected->path.empty()) {
        rp.generating = false;
        rp.generationFailed.store(true);
        rp.generationErrorMsg = "No model selected — import a model before generating.";
        Logger::error("Generation aborted: no model selected");
        return;
    }

    // Hires mode "Upscaler": the upscaler runs with the SD model loaded. When it
    // is not expected to fit on the card the user decides, before anything
    // starts: the click is dropped here and their answer starts the run again
    // (handleEvent). Nothing detected, or no memory figure for the upscaler:
    // no question, it runs on the GPU.
    const upscale::UpscalerInfo* hiresUpscaler = nullptr;
    if (sp.generationParams.hires.enabled && sp.currentModelHiresCapable()
        && sp.effectiveHiresMode() == UpscaleMode::Upscaler && route != HiresUpscalerRoute::Pixel) {
        hiresUpscaler = upscale::select(upscalers_, config.upscalerId);
        if (hiresUpscaler && route == HiresUpscalerRoute::Ask && hiresUpscaler->vramMb > 0) {
            const gpu::GpuMemory mem = gpuMemory_.latest();
            const std::int64_t other   = std::max<std::int64_t>(gpuOtherUsedMb_, 0);
            const std::int64_t modelMb = sp.currentModelType() == ModelType::SDXL ? gpu::kSdxlModelMb
                                                                                 : gpu::kSd15ModelMb;
            if (gpu::fitsBeside(mem, other, modelMb, hiresUpscaler->vramMb) == gpu::Fit::No) {
                const auto gb = [](std::int64_t mb) {
                    char buf[32];
                    std::snprintf(buf, sizeof buf, "%.1f GB", static_cast<double>(mb) / 1024.0);
                    return std::string(buf);
                };
                Logger::info("Hires upscaler not expected to fit on the GPU: card " + gb(mem.totalMb)
                             + ", other programs " + gb(other) + ", model " + gb(modelMb)
                             + ", upscaler " + gb(hiresUpscaler->vramMb) + " - asking");
                view.choiceModal.ask(
                    "The upscaler may not fit on the graphics card",
                    hiresUpscaler->name + " needs about " + gb(hiresUpscaler->vramMb)
                        + " next to the image model (about " + gb(modelMb) + "). The card has "
                        + gb(mem.totalMb) + (other > 0 ? ", " + gb(other) + " of it used by other programs." : ".")
                        + "\nWhen it does not fit the run does not fail, it becomes very slow."
                        + "\nOn the processor the upscale step takes one to three minutes instead of a few seconds; "
                          "the result is the same. Pixel is the plain resize, for this image only.",
                    {{"Upscaler on the processor", true, kHiresOnCpu},
                     {"Use Pixel this time", false, kHiresAsPixel},
                     {"Cancel", false, kHiresCancel}});
                return;
            }
        }
    }

    const auto now = std::chrono::system_clock::now().time_since_epoch().count();
    std::error_code ec;
    std::filesystem::create_directories(outputDirOf(config), ec);
    if (config.outputDir.empty() || !std::filesystem::is_directory(outputDirOf(config), ec)) {
        rp.generating = false;
        rp.generationFailed.store(true);
        rp.generationErrorMsg = "Output directory is not usable: '" + config.outputDir
                              + "' — fix it in Settings.";
        Logger::error("Generation aborted: output directory not usable: " + config.outputDir);
        return;
    }

    const std::string filename = gallery::outputFileName(static_cast<std::int64_t>(now));
    const std::filesystem::path rawOutPath = std::filesystem::path(outputDirOf(config)) / filename;
    // The image to show when the run succeeds: the last one of a batch (a batch
    // writes <name>_1.png … <name>_N.png, never <name>.png itself).
    rp.lastImagePath = gallery::batchImagePath(rawOutPath.string(),
                                               sp.generationParams.numImages,
                                               sp.generationParams.numImages);
    // With the contact sheet on, the sheet: it is what the batch is looked at
    // through. When it was not made (fewer than two images came out) the
    // gallery falls back on its newest image.
    if (sp.generationParams.contactSheet && sp.generationParams.numImages > 1)
        rp.lastImagePath = sheet::batchSheetPath(rawOutPath.string());
    batchBasePath_ = rawOutPath.string();
    batchTotal_    = sp.generationParams.numImages;

    parkLlm();   // leave the LLM's VRAM to the image model
    Logger::info("GPU memory at the start of the generation: " + gpu::describe(gpuMemory_.latest()));

    // A run that fails or is stopped with nothing written comes back on the
    // image shown before it (on nothing when nothing was selected).
    reselectOnFailure_ = rp.displayedImagePath;
    rp.generating = true;
    rp.generationDone.store(false);
    rp.cancelToken.store(false);
    rp.generationStep.store(0);
    rp.generationStage.store(GenerationStage::Idle);
    rp.resultLoaded = false;
    rp.resultPending = false;   // a picture still being decoded is no longer wanted
    rp.displayedImagePath.clear();
    rp.generationFailed.store(false);
    rp.generationErrorMsg.clear();

    rp.generationTotalImages.store(sp.generationParams.numImages);

    // In Blocks the prompt carries its cut into blocks, saved with the image.
    Prompt dsl = sp.promptDsl();
    // The prompt as typed, for the generation data saved in the image: the
    // model's quality boosters are added below and belong to the model's
    // settings, not to the prompt.
    const Prompt& typedPrompt = dsl;

    const ModelDefaults* modelDefaults = nullptr;
    if (const auto it = config.modelConfigs.find(selected->id); it != config.modelConfigs.end())
        modelDefaults = &it->second;

    // The size: a field still being typed in is read now.
    sp.commitSizeFields();
    sp.commitColourFields();

    // The job, from what the screen holds: the rules are jobbuilder::build's.
    jobbuilder::Request request;
    request.prompt         = compilePositive(typedPrompt, modelDefaults);
    request.negativePrompt = PromptCompiler::compileNegative(dsl);
    request.typedPrompt    = typedPrompt;
    request.outputPath     = rawOutPath.string();
    request.modelDir       = selected->path;
    request.modelId        = selected->id;
    request.modelName      = selected->displayName;
    request.modelType      = selected->type;
    request.capabilities   = selected->capabilities;
    request.panel          = sp.generationParams;
    // ControlNet: off unless the card is on with a ControlNet and an image.
    request.control        = sp.controlConfig();
    request.detectorDir    = platform::appPath(config.detectorDir);
    // A prompt per region: the REGIONS card.
    request.regionsOn      = sp.regionsOn;
    request.regionCard     = compiledRegionCard(sp, selected->type);
    // Inpainting: the mask painted on the Edit source goes with this run only.
    if (!rp.maskCanvas.empty()) {
        request.maskGrey = &rp.maskCanvas.grey();
        request.maskW    = rp.maskCanvas.width();
        request.maskH    = rp.maskCanvas.height();
    }
    // The seed is drawn here, not deep in the pipeline, so that it can be
    // written back into the field.
    request.seedLocked = sp.seedLocked && !sp.seedField.empty();
    request.seedText   = sp.seedField.text();
    request.freshSeed  = sd::randomSeed();
    request.loras      = jobbuilder::tickedLoras(sp.availableLoras, sp.loraSelected, sp.loraScales,
                                                 sp.lorasShown());
    // Upscaler mode: the upscaler chosen above and where it runs.
    request.hiresUpscaler = hiresUpscaler;
    request.upscalerOnCpu = route == HiresUpscalerRoute::Cpu;

    jobbuilder::Built built = jobbuilder::build(request);
    if (built.seed.drawn) {
        sp.seedField.setText(std::to_string(built.seed.value));
        sp.seedLocked = false;
    }

    GenerationProgress progress;
    progress.step         = &rp.generationStep;
    progress.currentImage = &rp.generationImageNum;
    progress.stage        = &rp.generationStage;
    progress.preview      = &rp.generationPreview;
    GenerationJob job = std::move(built.job);
    GenerationService* generationService = &generationService_;

    GenerationCallbacks callbacks;
    callbacks.onError = [failed = &rp.generationFailed,
                         errorMsg = &rp.generationErrorMsg](const std::string& err) {
        *errorMsg = err;
        failed->store(true);
    };

    startGenerationTask(
        view,
        [job = std::move(job), generationService, progress,
         callbacks = std::move(callbacks)](std::stop_token st) mutable {
            generationService->run(job, progress, callbacks, std::move(st));
        });
}

// "Upscale" on the shown image. Runs on the generation thread, so it can never
// overlap a generation, and reports through the same progress overlay.
// The images marked in the gallery side by side in one new file.
//No model: it runs as a job so that the
// window does not wait for the files to be read.
void ImageGeneratorController::launchSheet(ImageGeneratorView& view) {
    auto& rp = view.resultPanel;
    if (generationThread_.joinable()) return;   // one job at a time (see launchGeneration)
    if (rp.markedPaths.size() < 2) return;      // the button is disabled
    rp.detailing = false;
    rp.generationErrorTitle = ResultPanel::kFailedTitle;

    std::error_code ec;
    std::filesystem::create_directories(outputDirOf(config), ec);
    if (config.outputDir.empty() || !std::filesystem::is_directory(outputDirOf(config), ec)) {
        rp.generationFailed.store(true);
        rp.generationErrorMsg = "Output directory is not usable: '" + config.outputDir
                              + "' \xe2\x80\x94 fix it in Settings.";
        Logger::error("Contact sheet aborted: output directory not usable: " + config.outputDir);
        return;
    }

    SheetJob job;
    job.sourcePaths = rp.markedPaths;
    const auto now = std::chrono::system_clock::now().time_since_epoch().count();
    job.outputPath = (std::filesystem::path(outputDirOf(config))
                      / sheet::sheetFileName(static_cast<std::int64_t>(now))).string();

    rp.lastImagePath   = job.outputPath;
    reselectOnFailure_ = rp.displayedImagePath;

    rp.composingSheet = true;
    rp.generating = true;
    rp.generationDone.store(false);
    rp.cancelToken.store(false);
    rp.generationStep.store(0);
    rp.generationStepTotal.store(0);
    rp.generationImageNum.store(1);
    rp.generationTotalImages.store(1);
    rp.generationStage.store(GenerationStage::ComposingSheet);
    rp.resultLoaded = false;
    rp.resultPending = false;   // a picture still being decoded is no longer wanted
    rp.displayedImagePath.clear();
    rp.generationFailed.store(false);
    rp.generationErrorMsg.clear();

    Logger::info("Contact sheet requested: " + std::to_string(job.sourcePaths.size()) + " images");

    GenerationProgress progress;
    progress.stage = &rp.generationStage;

    GenerationCallbacks callbacks;
    callbacks.onError = [failed = &rp.generationFailed,
                         errorMsg = &rp.generationErrorMsg](const std::string& err) {
        *errorMsg = err;
        failed->store(true);
    };

    GenerationService* generationService = &generationService_;
    startGenerationTask(
        view,
        [job = std::move(job), generationService, progress,
         callbacks = std::move(callbacks)](std::stop_token) mutable {
            generationService->runSheet(job, progress, callbacks);
        });
}

// The painted area of the Edit source in a new colour, into a new file.
//No model: it runs as a job so that the window
// does not wait for the image to be read and written.
void ImageGeneratorController::launchRecolour(ImageGeneratorView& view) {
    auto& rp = view.resultPanel;
    auto& sp = view.settingsPanel;
    if (generationThread_.joinable()) return;   // one job at a time (see launchGeneration)
    const std::string source = sp.generationParams.initImagePath;
    if (source.empty() || rp.maskCanvas.empty()) return;   // the row is not shown
    sp.commitColourFields();
    rp.detailing = false;
    rp.generationErrorTitle = ResultPanel::kFailedTitle;

    std::error_code ec;
    std::filesystem::create_directories(outputDirOf(config), ec);
    if (config.outputDir.empty() || !std::filesystem::is_directory(outputDirOf(config), ec)) {
        rp.generationFailed.store(true);
        rp.generationErrorMsg = "Output directory is not usable: '" + config.outputDir
                              + "' \xe2\x80\x94 fix it in Settings.";
        Logger::error("Recolour aborted: output directory not usable: " + config.outputDir);
        return;
    }

    recolour::Request job;
    job.sourcePath = source;
    const auto now = std::chrono::system_clock::now().time_since_epoch().count();
    job.outputPath = (std::filesystem::path(outputDirOf(config))
                      / gallery::outputFileName(static_cast<std::int64_t>(now))).string();
    job.maskGrey = rp.maskCanvas.grey();
    job.maskW    = rp.maskCanvas.width();
    job.maskH    = rp.maskCanvas.height();
    job.colour   = sp.recolourColour;
    job.feather  = sp.generationParams.maskFeather;

    rp.lastImagePath   = job.outputPath;
    reselectOnFailure_ = rp.displayedImagePath;

    rp.generating = true;
    rp.generationDone.store(false);
    rp.cancelToken.store(false);
    rp.generationStep.store(0);
    rp.generationStepTotal.store(0);
    rp.generationImageNum.store(1);
    rp.generationTotalImages.store(1);
    rp.generationStage.store(GenerationStage::Recolouring);
    rp.resultLoaded = false;
    rp.resultPending = false;   // a picture still being decoded is no longer wanted
    rp.displayedImagePath.clear();
    rp.generationFailed.store(false);
    rp.generationErrorMsg.clear();

    Logger::info("Recolour requested: " + source + " in #" + inpaint::hexOfColour(job.colour));

    GenerationProgress progress;
    progress.stage = &rp.generationStage;

    GenerationCallbacks callbacks;
    callbacks.onError = [failed = &rp.generationFailed,
                         errorMsg = &rp.generationErrorMsg](const std::string& err) {
        *errorMsg = err;
        failed->store(true);
    };

    GenerationService* generationService = &generationService_;
    startGenerationTask(
        view,
        [job = std::move(job), generationService, progress,
         callbacks = std::move(callbacks)](std::stop_token) mutable {
            generationService->runRecolour(job, progress, callbacks);
        });
}

void ImageGeneratorController::showUpscalerInUse(ImageGeneratorView& view) {
    auto& rp = view.resultPanel;
    const upscale::UpscalerInfo* upscaler = upscale::select(upscalers_, config.upscalerId);
    rp.upscaleAvailable = upscaler != nullptr;
    rp.upscalerChosen   = upscaler ? static_cast<int>(upscaler - upscalers_.data()) : -1;
    rp.upscaleMaxScale  = upscaler ? upscaler->scale : 4;
    rp.upscaleScale     = std::min(rp.upscaleScale, rp.upscaleMaxScale);
    view.settingsPanel.upscalerAvailable = upscaler != nullptr;
    view.settingsPanel.upscalerName      = upscaler ? upscaler->name : std::string();
}

void ImageGeneratorController::launchUpscale(ImageGeneratorView& view) {
    auto& rp = view.resultPanel;
    if (generationThread_.joinable()) return;   // one job at a time (see launchGeneration)
    rp.detailing = false;
    rp.generationErrorTitle = ResultPanel::kFailedTitle;

    const std::string source = rp.displayedImagePath;
    const upscale::UpscalerInfo* upscaler = upscale::select(upscalers_, config.upscalerId);
    if (source.empty() || !upscaler) return;    // the button is disabled in both cases

    std::error_code ec;
    std::filesystem::create_directories(outputDirOf(config), ec);
    if (config.outputDir.empty() || !std::filesystem::is_directory(outputDirOf(config), ec)) {
        rp.generationFailed.store(true);
        rp.generationErrorMsg = "Output directory is not usable: '" + config.outputDir
                              + "' \xe2\x80\x94 fix it in Settings.";
        Logger::error("Upscale aborted: output directory not usable: " + config.outputDir);
        return;
    }

    UpscaleJob job;
    job.sourcePath = source;
    const auto now = std::chrono::system_clock::now().time_since_epoch().count();
    job.outputPath = (std::filesystem::path(outputDirOf(config))
                      / gallery::outputFileName(static_cast<std::int64_t>(now))).string();
    job.upscaler   = *upscaler;
    job.scale      = std::clamp(rp.upscaleScale, 1, upscaler->scale);

    rp.lastImagePath   = job.outputPath;
    reselectOnFailure_ = source;

    parkLlm();   // leave the LLM's VRAM to the upscaler
    Logger::info("GPU memory at the start of the upscale: " + gpu::describe(gpuMemory_.latest()));

    rp.generating = true;
    rp.generationDone.store(false);
    rp.cancelToken.store(false);
    rp.generationStep.store(0);
    rp.generationStepTotal.store(0);
    rp.generationImageNum.store(1);
    rp.generationTotalImages.store(1);
    rp.generationStage.store(GenerationStage::Upscaling);
    rp.resultLoaded = false;
    rp.resultPending = false;   // a picture still being decoded is no longer wanted
    rp.displayedImagePath.clear();
    rp.generationFailed.store(false);
    rp.generationErrorMsg.clear();

    Logger::info("Upscale requested: " + source + " x" + std::to_string(job.scale)
                 + " with " + upscaler->id);

    GenerationProgress progress;
    progress.step      = &rp.generationStep;
    progress.stepTotal = &rp.generationStepTotal;
    progress.stage     = &rp.generationStage;

    GenerationCallbacks callbacks;
    callbacks.onError = [failed = &rp.generationFailed,
                         errorMsg = &rp.generationErrorMsg](const std::string& err) {
        *errorMsg = err;
        failed->store(true);
    };

    GenerationService* generationService = &generationService_;
    startGenerationTask(
        view,
        [job = std::move(job), generationService, progress,
         callbacks = std::move(callbacks)](std::stop_token st) mutable {
            generationService->runUpscale(job, progress, callbacks, std::move(st));
        });
}

// "Detail" on the shown image: its faces redrawn one by one with the model, the
// prompt and the settings the image was made with (read from its generation
// data), saved as a new file. Runs on the generation thread, like Upscale.
void ImageGeneratorController::launchDetail(ImageGeneratorView& view) {
    auto& sp = view.settingsPanel;
    auto& rp = view.resultPanel;
    if (generationThread_.joinable()) return;   // one job at a time (see launchGeneration)
    rp.detailing = false;
    rp.generationErrorTitle = ResultPanel::kFailedTitle;

    // The button is disabled in each of these cases (selectGalleryImage).
    const std::string source = rp.displayedImagePath;
    if (source.empty()) return;
    const std::optional<gallery::GenerationRecord> record = recordOfShown(rp);
    const detect::DetectorInfo* detector = detect::select(detectors_.detectors, detect::Task::Pose, "");
    if (!record || !detector) return;
    const auto model = std::find_if(sp.models.begin(), sp.models.end(),
        [&](const SettingsPanel::ModelEntry& m) { return m.id == record->modelId; });
    if (model == sp.models.end() || !model->capabilities.vaeEncoderAvailable) return;

    const auto fail = [&](const std::string& message) {
        rp.generationFailed.store(true);
        rp.generationErrorMsg = message;
        Logger::error("Detail aborted: " + message);
    };
    std::error_code ec;
    std::filesystem::create_directories(outputDirOf(config), ec);
    if (config.outputDir.empty() || !std::filesystem::is_directory(outputDirOf(config), ec)) {
        fail("Output directory is not usable: '" + config.outputDir + "' \xe2\x80\x94 fix it in Settings.");
        return;
    }

    DetailJob job;
    sd::DetailRequest& request = job.request;
    request.sourcePath     = source;
    const auto now = std::chrono::system_clock::now().time_since_epoch().count();
    request.outputPath     = (std::filesystem::path(outputDirOf(config))
                              / gallery::outputFileName(static_cast<std::int64_t>(now))).string();
    request.modelDir       = model->path;
    request.prompt         = record->compiledPrompt;
    request.negativePrompt = record->compiledNegative;
    request.detector       = *detector;
    sd::applyRecord(*record, request.params);
    job.loraCompatible     = model->capabilities.loraCompatible;
    // The image's LoRAs: the record has the file names. Without one of them the
    // faces would be redrawn in another style than the rest of the image.
    for (const auto& lora : record->loras) {
        const auto file = std::find_if(sp.availableLoras.begin(), sp.availableLoras.end(),
            [&](const std::string& path) { return std::filesystem::path(path).filename().string() == lora.file; });
        if (file == sp.availableLoras.end()) {
            fail("This image was made with the LoRA " + lora.file + ", which is not in the LoRA folder: "
                 "its faces cannot be redrawn in the same style.");
            return;
        }
        request.params.loras.push_back({*file, lora.scale});
    }

    rp.lastImagePath   = request.outputPath;
    reselectOnFailure_ = source;

    parkLlm();   // leave the LLM's VRAM to the image model
    Logger::info("GPU memory at the start of the detail: " + gpu::describe(gpuMemory_.latest()));

    rp.generating = true;
    rp.detailing  = true;
    rp.generationDone.store(false);
    rp.cancelToken.store(false);
    rp.generationStep.store(0);
    rp.generationStepTotal.store(0);
    rp.generationImageNum.store(0);
    rp.generationTotalImages.store(0);
    rp.generationStage.store(GenerationStage::DetectingFaces);
    rp.resultLoaded = false;
    rp.resultPending = false;   // a picture still being decoded is no longer wanted
    rp.displayedImagePath.clear();
    rp.generationFailed.store(false);
    rp.generationErrorMsg.clear();

    Logger::info("Detail requested: " + source + " with " + model->id + ", strength "
                 + std::to_string(request.strength) + ", detector " + detector->id);

    GenerationProgress progress;
    progress.step         = &rp.generationStep;
    progress.stepTotal    = &rp.generationStepTotal;
    progress.currentImage = &rp.generationImageNum;
    progress.imageTotal   = &rp.generationTotalImages;
    progress.stage        = &rp.generationStage;
    progress.preview      = &rp.generationPreview;

    GenerationCallbacks callbacks;
    callbacks.onError = [failed = &rp.generationFailed,
                         errorMsg = &rp.generationErrorMsg](const std::string& err) {
        *errorMsg = err;
        failed->store(true);
    };
    // Nothing redrawn: said in the same banner, under its own title. The source
    // image is shown again (reselectOnFailure_).
    callbacks.onNothing = [failed = &rp.generationFailed, errorMsg = &rp.generationErrorMsg,
                           title = &rp.generationErrorTitle](std::string heading, std::string text) {
        *title    = std::move(heading);
        *errorMsg = std::move(text);
        failed->store(true);
    };

    GenerationService* generationService = &generationService_;
    startGenerationTask(
        view,
        [job = std::move(job), generationService, progress,
         callbacks = std::move(callbacks)](std::stop_token st) mutable {
            generationService->runDetail(job, progress, callbacks, std::move(st));
        });
}

void ImageGeneratorController::startGenerationTask(ImageGeneratorView& view,
                                                   std::function<void(std::stop_token)> task) {
    auto& rp = view.resultPanel;
    const int myId = ++rp.generationId;
    auto* done  = &rp.generationDone;
    auto* idPtr = &rp.generationId;

    // Stop + join the previous thread BEFORE constructing the new one. (Plain
    // move-assignment would start the new thread first and only then stop/join
    // the old one, letting two pipelines overlap.) launchGeneration() already
    // refuses to start while a thread is alive, so this is defence in depth.
    if (generationThread_.joinable()) {
        generationThread_.request_stop();
        generationThread_.join();
    }
    generationThread_ = std::jthread(
        [task = std::move(task), done, idPtr, myId](std::stop_token st) mutable {
            task(std::move(st));
            if (idPtr->load() == myId) done->store(true);
        });
}

// How strongly the LLM rewrites the prompt (LLMRequest::strength; > 0.7 is the
// "strong" wording). Its own constant: it used to be the img2img strength slider,
// which is 1.0 outside edit mode and has nothing to do with the prompt in it.
static constexpr float kEnhanceStrength = 1.0f;

void ImageGeneratorController::launchEnhancement(ImageGeneratorView& view) {
    auto& sp  = view.settingsPanel;
    auto& llm = view.llmBar;

    // Enhance rewrites one text: not on a prompt in blocks (the bar says so).
    // Reached when the form changed while the LLM was loading for an Enhance.
    if (sp.blocksMode) return;

    llm.enhancing = true;
    llm.lastError.clear();

    const std::string posCapture  = sp.positiveArea.getText();
    const std::string instruction = llm.instructionArea.getText();
    const auto* selectedModel     = sp.currentModel();
    const std::string modelName   = selectedModel ? selectedModel->id : std::string{};

    std::string effectiveInstruction = instruction;
    if (effectiveInstruction.empty()) {
        const auto it = config.modelConfigs.find(modelName);
        if (it != config.modelConfigs.end() && !it->second.llmHint.empty())
            effectiveInstruction = it->second.llmHint;
    }

    std::shared_ptr<IPromptEnhancer> enhCopy = enhancer;

    enhanceLaunchPositive_ = posCapture;
    enhanceStop_.source = std::stop_source{};   // a fresh one per run
    enhancementFuture_ = std::async(std::launch::async,
        [posCapture, effectiveInstruction, modelType = cachedModelType_,
         enhCopy, strength = kEnhanceStrength,
         stop = enhanceStop_.source.get_token()]() -> LLMResponse {
            LLMRequest req;
            req.prompt      = posCapture;
            req.instruction = effectiveInstruction;
            req.model       = modelType;
            req.strength    = strength;
            return enhCopy->transform(req, stop);
        });
}

void ImageGeneratorController::selectGalleryImage(ImageGeneratorView& view, int index) {
    auto& rp = view.resultPanel;
    if (index < 0 || index >= static_cast<int>(rp.gallery.size())) {
        rp.selectedIndex = -1;
        clearSelectedGalleryImage(rp);
        return;
    }

    rp.selectedIndex = index;
    const auto& item = rp.gallery[static_cast<size_t>(index)];

    // The file already shown (the gallery read again after a run, a delete, a
    // change of model, the menu) is not decoded again: a large image is a
    // visible hitch each time.
    const bool alreadyShown = rp.resultLoaded && shownPath_ == item.path && shownModified_ == item.modified;
    const bool alreadyAsked = rp.resultPending && shownWanted_.path == item.path
                              && shownWanted_.modified == item.modified;
    if (alreadyShown) {
        // The picture on screen is this one (also when the user came back to
        // it before another was decoded): nothing to decode, nothing awaited.
        shownQueue_.clear();
        rp.resultPending = false;
    } else if (alreadyAsked) {
        // Being decoded already.
    } else if (rp.resultLoaded) {
        // Another picture is on screen: it stays while this one is decoded on
        // the worker (a 4096 px image is a visible hitch on each arrow key
        // otherwise). takeShownImage() swaps the texture.
        shownQueue_.clear();
        shownWanted_ = {item.path, item.modified};
        shownQueue_.submit(shownWanted_, [path = item.path] {
            sf::Image img;
            if (!img.loadFromFile(path)) return sf::Image{};
            return img;
        });
        rp.resultPending = true;
    } else {
        // Nothing on screen (the start, the end of a run): decoded here, so the
        // panel does not show its empty state for a few frames first.
        sf::Image img;
        if (!img.loadFromFile(item.path)) {
            clearSelectedGalleryImage(rp);
            return;
        }
        rp.resultTexture.loadFromImage(img);
        shownPath_     = item.path;
        shownModified_ = item.modified;
        rp.resultLoaded = true;
    }
    rp.displayedImagePath = item.path;
    rp.validationChips.clear();

    // Generation data for the Info column: read from the file's text chunks
    // (not the picture), so it costs nothing next to the decode above.
    rp.infoRows.clear();
    rp.reuseNote.clear();
    shownRecordPath_.clear();   // a selection reads the file again: it may have been replaced
    if (const auto& record = recordOfShown(rp)) {
        const auto& models = view.settingsPanel.models;
        const bool installed = std::any_of(models.begin(), models.end(),
            [&](const SettingsPanel::ModelEntry& m) { return m.id == record->modelId; });
        rp.infoRows = gallery::summarize(*record, installed);
        // Made from another image: the images it came from, back to the first.
        const auto steps = gallery::historyRows(gallery::history(std::filesystem::path(item.path)));
        rp.infoRows.insert(rp.infoRows.end(), steps.begin(), steps.end());
    }
    refreshDetailAvailability(view);
}

const std::optional<gallery::GenerationRecord>& ImageGeneratorController::recordOfShown(const ResultPanel& rp) {
    if (shownRecordPath_ != rp.displayedImagePath || rp.displayedImagePath.empty()) {
        shownRecordPath_ = rp.displayedImagePath;
        shownRecord_     = rp.displayedImagePath.empty()
            ? std::nullopt : gallery::readRecord(std::filesystem::path(rp.displayedImagePath));
    }
    return shownRecord_;
}

// Whether the shown image can be detailed, and when not, why: the faces are
// redrawn with the model the image was made with, so its data and that model
// are needed.
void ImageGeneratorController::refreshDetailAvailability(ImageGeneratorView& view) {
    auto& rp = view.resultPanel;
    rp.detailAvailable = false;
    rp.detailNote.clear();
    if (rp.displayedImagePath.empty()) return;
    const auto& record = recordOfShown(rp);
    const auto& models = view.settingsPanel.models;
    const auto model = !record ? models.end() : std::find_if(models.begin(), models.end(),
        [&](const SettingsPanel::ModelEntry& m) { return m.id == record->modelId; });
    if (!record)
        rp.detailNote = "Detail needs an image made in the app";
    else if (model == models.end())
        rp.detailNote = "Detail: the image's model is not installed";
    else if (!model->capabilities.vaeEncoderAvailable)
        rp.detailNote = "Detail: the image's model has no VAE encoder";
    else if (!detect::select(detectors_.detectors, detect::Task::Pose, ""))
        rp.detailNote = "Detail: no pose detector installed";
    else
        rp.detailAvailable = true;
}

// "Reuse" on the shown image: its generation data goes back in the settings
// panel, so that Generate gives that image again (the seed is locked). The
// record is the one read when the image was selected (recordOfShown), copied:
// what follows changes the selection's settings, not the record.
void ImageGeneratorController::reuseImageSettings(ImageGeneratorView& view) {
    auto& sp = view.settingsPanel;
    auto& rp = view.resultPanel;
    const std::optional<gallery::GenerationRecord> record = recordOfShown(rp);
    if (!record) return;

    std::vector<gallery::ReuseModel> models;
    models.reserve(sp.models.size());
    for (const auto& m : sp.models) models.push_back({m.id, m.capabilities.loraCompatible});
    // ControlNet: the record holds the file name of its image. It is looked
    // for among the generated images, then as the image the card holds now.
    gallery::ReuseControl control;
    std::string controlImage;
    if (record->control.enabled) {
        for (const auto& e : controlNets_) control.installedIds.push_back(e.id);
        std::error_code ec;
        const auto inOutput = std::filesystem::path(outputDirOf(config)) / record->control.source;
        if (std::filesystem::is_regular_file(inOutput, ec))
            controlImage = inOutput.string();
        else if (std::filesystem::path(sp.controlImagePath).filename().string() == record->control.source
                 && std::filesystem::is_regular_file(sp.controlImagePath, ec))
            controlImage = sp.controlImagePath;
        control.imageFound = !controlImage.empty();
        for (const auto& d : detectors_.detectors)
            (d.task == detect::Task::Pose ? control.poseDetectorIds : control.depthDetectorIds).push_back(d.id);
    }
    const gallery::ReusePlan plan =
        gallery::planReuse(*record, models, sp.selectedModelIdx, sp.availableLoras, control);

    // An image made from blocks gives its blocks back; any other one a
    // classic prompt.
    if (plan.inBlocks) sp.setPrompt(record->prompt);
    else               sp.setClassicPrompt(plan.positive, plan.negative);

    auto& gp = sp.generationParams;
    gp.numSteps              = std::max(record->steps, 1);
    gp.guidanceScale         = record->cfg;
    gp.sampler               = sd::samplerFromId(record->sampler).value_or(Sampler::DpmPp2M);
    gp.schedule              = sd::scheduleFromId(record->schedule).value_or(NoiseSchedule::Karras);
    gp.negativeGuidanceScale = record->negativeCfg;
    gp.cfgRescale            = record->cfgRescale;
    gp.width                 = record->width;
    gp.height                = record->height;
    // Hires off keeps the slider values as they are, for the next time it is
    // turned on.
    gp.hires.enabled = record->hires.enabled;
    if (record->hires.enabled) {
        // "upscaler" without an upscaler installed is shown and run as Pixel
        // (SettingsPanel::effectiveHiresMode).
        gp.hires.mode     = record->hires.mode == "latent"   ? UpscaleMode::Latent
                          : record->hires.mode == "upscaler" ? UpscaleMode::Upscaler
                                                             : UpscaleMode::Pixel;
        gp.hires.scale    = record->hires.scale;
        gp.hires.strength = record->hires.strength;
        gp.hires.steps    = record->hires.steps;
    }

    sp.seedField.setText(std::to_string(record->seed));
    sp.seedLocked = true;

    // Same as a preset that switches model: sync the tracked index so update()
    // does not take it for a model change by hand and put the model's default
    // steps / CFG over the ones just restored.
    if (plan.modelIndex >= 0 && plan.modelIndex != sp.selectedModelIdx) {
        sp.selectedModelIdx = plan.modelIndex;
        if (viewInitialized) lastModelIdx = plan.modelIndex;
        cachedModelType_ = sp.currentModelType();
    }
    // The image's model may not be installed: its size on the model selected.
    sp.cancelSizeFields();
    fitSizeToModel(sp);

    // Regions: the card on with the record's, or off. Off keeps its texts.
    if (plan.regions) sp.setRegionCard(*plan.regions);
    else              sp.setRegionsOn(false);

    // ControlNet: on with the record's, or off (Generate then gives the image
    // of a record made without one). Off keeps the card's values.
    sp.controlOn = plan.controlOn;
    if (plan.controlOn) {
        // The card's own edge detail stays when the record does not hold one.
        controlnet::CardSettings card = sp.controlCardSettings();
        card.id       = record->control.model;
        card.image    = controlImage;
        card.strength = record->control.strength;
        controlnet::applyImageSpec(record->control.image, card);
        if (plan.controlOtherDetector) card.detector.clear();   // the first one installed
        putOnControlCard(sp, card);
    }

    // The image's LoRAs replace the ticks of its family; the other family's
    // stay for a model of theirs (the model is the image's by now).
    for (std::size_t i = 0; i < sp.loraSelected.size(); ++i)
        if (sp.loraShown(i)) sp.loraSelected[i] = false;
    for (const auto& lora : plan.loras) {
        const auto i = static_cast<std::size_t>(lora.index);
        if (i >= sp.loraSelected.size() || i >= sp.loraScales.size() || i >= sp.loraScaleFields.size())
            continue;
        sp.loraSelected[i] = true;
        sp.loraScales[i]   = lora.scale;
        char text[32];
        std::snprintf(text, sizeof text, "%.4g", static_cast<double>(lora.scale));
        sp.loraScaleFields[i].setText(text);
    }

    // The panel no longer shows the active preset's settings: "save" must not
    // write these over it.
    sp.activePresetId.clear();
    dslDirty_ = true;

    std::string note;
    for (const auto& n : plan.notes) note += (note.empty() ? "" : "  \xc2\xb7  ") + n;
    rp.reuseNote = note;
    Logger::info("Settings reused from " + rp.displayedImagePath
                 + (note.empty() ? std::string() : " (" + note + ")"));
}

// The card set to these values: restoring it at start, applying a preset,
// Reuse. The ControlNet is selected by id when the list is next filled.
void ImageGeneratorController::putOnControlCard(SettingsPanel& sp, const controlnet::CardSettings& card) {
    sp.setControlCardSettings(card);
    wantControlNet(card.id);
    controlListKey_.clear();
}

// The CONTROLNET card of the settings panel, each frame: the ControlNets the
// selected model can run with, the two ways an image is given, and the
// preview of what the model will follow.
void ImageGeneratorController::updateControlNetCard(ImageGeneratorView& view) {
    auto& sp = view.settingsPanel;
    auto& rp = view.resultPanel;

    // The list follows the model's family; the ControlNet in use is kept by id.
    const ModelType type = sp.currentModelType();
    // The card as it was left at the last run of the app, once. An image that
    // is no longer there is not put back.
    if (!controlCardRestored_) {
        controlCardRestored_ = true;
        controlnet::CardSettings card = config.controlCard.settings;
        std::error_code ec;
        if (card.image.empty() || !std::filesystem::is_regular_file(card.image, ec)) card.image.clear();
        sp.controlOn = config.controlCard.on;
        putOnControlCard(sp, card);
        // Each family comes back on its own ControlNet, whichever model the
        // app starts on.
        controlWantedId_[0] = config.controlCard.idSd15;
        controlWantedId_[1] = config.controlCard.idSdxl;
    }

    // One choice per family: going to a model of the other family and back
    // keeps each.
    std::string& wanted = controlWantedId_[type == ModelType::SDXL ? 1 : 0];
    const std::string listKey = std::to_string(static_cast<int>(type)) + ":" + std::to_string(controlNets_.size());
    if (listKey != controlListKey_) {
        controlListKey_ = listKey;
        sp.controlNets.clear();
        sp.controlNetIdx = 0;
        for (const auto& e : controlnet::forModel(controlNets_, type)) {
            if (e.id == wanted) sp.controlNetIdx = static_cast<int>(sp.controlNets.size());
            sp.controlNets.push_back({e.id, e.name, e.dir, e.reads});
        }
    }
    if (static_cast<size_t>(sp.controlNetIdx) < sp.controlNets.size())
        wanted = sp.controlNets[static_cast<size_t>(sp.controlNetIdx)].id;
    // The list may have been filled with another ControlNet selected (another
    // model family, a preset, Reuse): the photo button follows it.
    sp.matchControlMethodToNet();

    // Kept across restarts, written when it changes; not while a slider is
    // being dragged (one write per mouse move).
    {
        AppConfig::ControlCard now{sp.controlOn, sp.controlCardSettings(), controlWantedId_[0], controlWantedId_[1]};
        now.settings.id = wanted;   // kept even when no ControlNet of this family is listed
        if (!(now == config.controlCard) && !sf::Mouse::isButtonPressed(sf::Mouse::Left)) {
            config.controlCard = now;
            config.save(platform::appPath("config.json"));
        }
    }

    const std::string selected = rp.getSelectedImagePath();
    sp.controlSelectedAvailable = !selected.empty();
    if (sp.controlChooseRequested) {
        // The dialog runs on its own thread: the window, and a run's progress
        // and live preview, go on while it is open. A click with the dialog
        // already open is dropped.
        sp.controlChooseRequested = false;
        // On the folder of the card's image, else of the last one chosen here,
        // else the output folder: not where another chooser of the app was.
        const std::string& near = !sp.controlImagePath.empty() ? sp.controlImagePath
                                : !lastControlPick_.empty()    ? lastControlPick_
                                :                                config.outputDir;
        imageDialog_.start([startDir = platform::dialogStartFolder(near, platform::executableDir())] {
            return platform::pickFile("Select the control image",
                                      {"Images", {"*.png", "*.jpg", "*.jpeg", "*.webp", "*.bmp"}}, startDir);
        });
    }
    if (const auto file = imageDialog_.poll(); file && !file->empty()) {
        sp.controlImagePath = *file;
        lastControlPick_    = *file;
    }
    if (sp.controlUseSelectedRequested) {
        sp.controlUseSelectedRequested = false;
        if (!selected.empty()) sp.controlImagePath = selected;
    }

    // The preview: the image as the model will read it, at the size of the
    // run. Made by controlPreview_ on its own thread, again only when what it
    // depends on changes; the result is taken here when it is ready.
    if (auto done = controlPreview_.poll(); done && done->key == controlPreviewKey_) {
        if (done->unreadable) {
            // An image that cannot be read is not kept: a run would fail on it.
            Logger::error("ControlNet: " + sp.controlImagePath + ": " + done->error);
            rp.reuseNote = "Control image not readable: "
                         + std::filesystem::path(sp.controlImagePath).filename().string();
            sp.controlImagePath.clear();
            sp.clearControlPreview();
            sp.controlPreviewNote.clear();
            controlPreviewKey_.clear();
        } else if (done->rgba.empty()) {
            sp.clearControlPreview();
            sp.controlPreviewNote = done->error == sd::kNoPoseFound ? "No pose found in this image" : done->error;
        } else {
            sp.setControlPreview(done->rgba.data(), static_cast<unsigned>(done->width),
                                 static_cast<unsigned>(done->height));
            sp.controlPreviewNote.clear();
        }
    }
    if (!sp.controlOn || sp.controlImagePath.empty()) {
        if (!controlPreviewKey_.empty()) { controlPreviewKey_.clear(); sp.clearControlPreview(); }
        sp.controlPreviewNote.clear();
        return;
    }
    // The control image as the run will read it: at the size of the run.
    const int w = sp.runSize().w;
    const int h = sp.runSize().h;
    const controlnet::ImageSpec spec = controlnet::imageSpec(sp.controlCardSettings());
    const auto* canny = std::get_if<controlnet::CannyEdges>(&spec);
    const bool  pose  = std::holds_alternative<controlnet::PoseOf>(spec);
    const bool  depth = std::holds_alternative<controlnet::DepthOf>(spec);
    // An image given as it is: cut to the run's shape or with bars, by the kind
    // of the ControlNet. That is part of the key (QA pass 21, H1: from an edge
    // ControlNet to a depth one the preview kept its bars until another image
    // was chosen).
    const auto* given = std::get_if<controlnet::AsGiven>(&spec);
    const std::string key = sp.controlImagePath + "|" + std::to_string(w) + "x" + std::to_string(h)
        + (canny ? "|edges " + std::to_string(canny->high)
           : pose || depth ? "|" + controlnet::recordName(spec) + " " + controlnet::detectorOf(spec)
                           : given && given->crop ? "|as given, cut" : "|as given");
    if (key == controlPreviewKey_) return;
    // A pose or depth needs a detector, and waits for the end of a generation:
    // the detector would take the CPU from it. The key is left as it was, so
    // the preview is asked for at the first frame after the run.
    if ((pose || depth) && sp.controlDetectorChoices().empty()) { sp.clearControlPreview(); return; }
    if ((pose || depth) && sp.generateBusy) return;
    controlPreviewKey_ = key;
    // The card keeps the preview's place until the new one is there.
    sp.awaitControlPreview();
    sp.controlPreviewNote = pose ? "Detecting pose..." : depth ? "Estimating depth..." : "";
    controlPreview_.request({key, sp.controlImagePath, spec, w, h, platform::appPath(config.detectorDir)});
}

void ImageGeneratorController::refreshGallery(ImageGeneratorView& view, const std::string& preferredSelection) {
    auto& rp = view.resultPanel;

    {
        // What the folder watch of update() compares with: a scan made for
        // another reason is not followed by a second one. Read before the
        // scan, so that a file that lands during it is seen at the next check.
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(outputDirOf(config), ec);
        if (!ec) lastOutputDirMtime_ = mtime;
    }
    const std::vector<gallery::ImageEntry> entries = gallery::scan(outputDirOf(config));

    // Drop what is queued (instant; never waits for a decode), keep the
    // thumbnails of unchanged files, and queue only the new / changed ones.
    // Newest-first order = display order, so the visible ones load first.
    thumbQueue_.clear();
    std::vector<ResultPanel::GalleryItem> fresh = buildGalleryItems(entries);
    const std::vector<std::size_t> missing = gallery::carryOverThumbnails(rp.gallery, fresh);
    rp.gallery = std::move(fresh);
    // A mark for the contact sheet goes with its file.
    std::erase_if(rp.markedPaths, [&rp](const std::string& path) {
        return std::none_of(rp.gallery.begin(), rp.gallery.end(),
                            [&path](const ResultPanel::GalleryItem& item) { return item.path == path; });
    });
    for (const std::size_t i : missing) {
        const auto& item = rp.gallery[i];
        thumbQueue_.submit({item.path, item.modified},
                           [path = item.path] { return loadThumbnail(path); });
    }

    const std::string target =
        preferredSelection.empty() ? rp.displayedImagePath : preferredSelection;
    const int selected = gallery::selectionAfterRefresh(rp.gallery, target, /*firstLoad=*/!galleryRead_);
    galleryRead_ = true;

    selectGalleryImage(view, selected);
}

// The picture decoded for the selected image, when it is ready: the texture is
// swapped here, on the main thread. A result for an image that is no longer
// the one wanted is dropped.
void ImageGeneratorController::takeShownImage(ImageGeneratorView& view) {
    auto& rp = view.resultPanel;
    for (auto& [key, img] : shownQueue_.takeResults()) {
        if (!rp.resultPending || key.path != shownWanted_.path || key.modified != shownWanted_.modified
            || key.path != rp.displayedImagePath)
            continue;
        rp.resultPending = false;
        if (img.getSize().x == 0 || !rp.resultTexture.loadFromImage(img)) {
            // A file that cannot be read is not shown, as when it is decoded at once.
            clearSelectedGalleryImage(rp);
            continue;
        }
        shownPath_     = key.path;
        shownModified_ = key.modified;
    }
}

void ImageGeneratorController::flushPendingThumbs(ImageGeneratorView& view) {
    auto& gallery = view.resultPanel.gallery;
    for (auto& [key, img] : thumbQueue_.takeResults()) {
        if (img.getSize().x == 0) continue;            // unreadable file: stays "No preview"
        // A job that was already running when the gallery was refreshed still
        // delivers: ignore it unless that exact file is still shown.
        for (auto& item : gallery) {
            if (item.path != key.path) continue;
            if (item.modified == key.modified) {
                auto tex = std::make_shared<sf::Texture>();
                if (tex->loadFromImage(img))
                    item.thumbnail = std::move(tex);
            }
            break;
        }
    }
}

// ── Event handling ────────────────────────────────────────────────────────────

void ImageGeneratorController::handleEvent(const sf::Event& e, sf::RenderWindow& win,
                                            ImageGeneratorView& view, AppScreen& appScreen) {
    if (e.type == sf::Event::Closed) { win.close(); return; }

    // A question is on screen: it takes every event. Escape = no answer.
    if (view.choiceModal.open) {
        if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape) {
            view.choiceModal.close();
            return;
        }
        view.choiceModal.handleEvent(e);
        const int answer = view.choiceModal.answer();
        if (answer >= 0) {
            // The only question so far: where the hires upscaler runs
            // (launchGeneration, which names the answers).
            view.choiceModal.close();
            if (answer == kHiresOnCpu)        launchGeneration(view, HiresUpscalerRoute::Cpu);
            else if (answer == kHiresAsPixel) launchGeneration(view, HiresUpscalerRoute::Pixel);
        }
        return;
    }

    // Escape: close modals/dropdowns in priority order, or navigate to menu
    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape) {
        if (view.menuBar.showSaveModal)       { view.menuBar.showSaveModal = false; return; }
        if (view.showSettings)                { view.showSettings = false;          return; }
        if (view.menuBar.showPresetDropdown)  { view.menuBar.showPresetDropdown = false; return; }
        if (view.settingsPanel.showModelDropdown) { view.settingsPanel.showModelDropdown = false; return; }
        if (view.resultPanel.showUpscalerList) { view.resultPanel.showUpscalerList = false; return; }
        if (view.settingsPanel.loraWordsOpen >= 0) { view.settingsPanel.loraWordsOpen = -1; return; }
        if (view.settingsPanel.showLoraPanel) {
            view.settingsPanel.showLoraPanel      = false;
            view.settingsPanel.activeLoraScaleIdx = -1;
            return;
        }
        if (view.settingsPanel.sizeInputActive()) { view.settingsPanel.cancelSizeFields(); return; }
        if (view.settingsPanel.colourInputActive()) { view.settingsPanel.cancelColourFields(); return; }
        if (view.settingsPanel.seedInputActive) { view.settingsPanel.seedInputActive = false; return; }
        // A focused text field: Escape only leaves the field.
        auto& sp = view.settingsPanel;
        if (sp.promptFieldActive() || view.llmBar.instructionArea.isActive()) {
            sp.clearPromptFocus();
            view.llmBar.instructionArea.setActive(false);
            return;
        }
        // Never leave the screen on a keypress while a run is alive (the Back
        // button still does, deliberately).
        if (generationThread_.joinable()) return;
        appScreen = AppScreen::MENU;
        galleryStale_ = true;
        return;
    }

    // Ctrl+Enter: generate from anywhere on the screen (same guard as the button).
    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Enter && e.key.control
        && !view.showSettings && !view.menuBar.showSaveModal) {
        if (!generationThread_.joinable()) launchGeneration(view);
        return;
    }

    // Settings modal intercepts all input while open
    if (view.showSettings) {
        if (view.settingsModal.handleEvent(e)) {
            if (view.settingsModal.saveRequested) {
                view.settingsModal.saveRequested = false;
                saveSettings(view);
            }
            if (view.settingsModal.cancelRequested) {
                view.settingsModal.cancelRequested = false;
                view.showSettings = false;
            }
            if (view.settingsModal.envClick != SettingsModal::EnvClick::None) {
                const bool primary = view.settingsModal.envClick == SettingsModal::EnvClick::Primary;
                view.settingsModal.envClick = SettingsModal::EnvClick::None;
                applyEnvRowAction(primary ? envRow_.primaryAction : envRow_.secondaryAction);
            }
            if (view.settingsModal.browseTarget != SettingsModal::BrowseTarget::None) {
                auto& m = view.settingsModal;
                // A browse already open keeps its target: this click is dropped.
                if (!folderDialog_.open()) {
                    browseTarget = m.browseTarget;
                    // The chooser opens on the field's folder, as the app reads it.
                    folderDialog_.start([startPath = platform::dialogStartFolder(
                                             m.browseField(browseTarget)->text(), platform::executableDir())] {
                        return platform::pickFolder(startPath);
                    });
                }
                m.browseTarget = SettingsModal::BrowseTarget::None;
            }
        }
        return;
    }

    // The list of the upscalers closes on a click anywhere else, the rail's
    // and the menu bar's included (they take their clicks before the result panel).
    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left)
        view.resultPanel.closeUpscalerListUnless(
            {static_cast<float>(e.mouseButton.x), static_cast<float>(e.mouseButton.y)});

    // MenuBar (handles save modal, preset dropdown, Back, Settings buttons)
    if (view.menuBar.handleEvent(e)) {
        if (view.menuBar.backRequested) {
            view.menuBar.backRequested = false;
            appScreen = AppScreen::MENU;
            galleryStale_ = true;
        }
        if (view.menuBar.settingsRequested) {
            view.menuBar.settingsRequested = false;
            openSettings(view);
        }
        if (!view.menuBar.selectedPresetId.empty()) {
            const auto p = presetManager.getPreset(view.menuBar.selectedPresetId);
            if (p) {
                applyPresetToSettings(*p, view.settingsPanel);
                // A note left by an earlier preset or Reuse no longer applies.
                view.resultPanel.reuseNote.clear();
                // The CONTROLNET card: a preset saved with it puts it back, any
                // other turns it off (its image and settings stay on the card).
                // As for Reuse, the card is turned off when the ControlNet or
                // the image is no longer there.
                if (!p->control.enabled) {
                    view.settingsPanel.controlOn = false;
                } else {
                    auto& panel = view.settingsPanel;
                    const auto& c = p->control.settings;
                    std::error_code ec;
                    const bool installed = std::any_of(controlNets_.begin(), controlNets_.end(),
                        [&](const controlnet::Entry& e) { return e.id == c.id; });
                    const bool imageFound = std::filesystem::is_regular_file(c.image, ec);
                    panel.controlOn = installed && imageFound;
                    if (panel.controlOn) {
                        putOnControlCard(panel, c);
                    } else {
                        view.resultPanel.reuseNote = !installed
                            ? "Preset: ControlNet not installed: " + controlnet::displayName(c.id)
                            : "Preset: ControlNet image not found: "
                              + std::filesystem::path(c.image).filename().string();
                        Logger::info(view.resultPanel.reuseNote);
                    }
                }
                // The preset may have switched model. Sync the tracked index so
                // update() does not treat it as a user model change and overwrite
                // the preset's steps/CFG with the model defaults.
                if (viewInitialized && view.settingsPanel.selectedModelIdx != lastModelIdx) {
                    lastModelIdx     = view.settingsPanel.selectedModelIdx;
                    cachedModelType_ = view.settingsPanel.currentModelType();
                    dslDirty_        = true;
                }
                view.settingsPanel.cancelSizeFields();
                fitSizeToModel(view.settingsPanel);
            }
            view.menuBar.selectedPresetId.clear();
        }
        if (view.menuBar.saveCurrentRequested) {
            view.menuBar.saveCurrentRequested = false;
            const std::string pid = view.settingsPanel.activePresetId;
            if (!pid.empty()) {
                presetManager.updateFromGeneration(pid, buildGenerationSettings(view));
                view.menuBar.setPresets(presetManager.getAllPresets(), pid);
            }
        }
        if (view.menuBar.saveConfirmed) {
            const std::string name = view.menuBar.saveNameField.text();
            view.menuBar.saveNameField.clear();
            view.menuBar.saveConfirmed = false;
            const auto preset = presetManager.createFromGeneration(
                buildGenerationSettings(view), name);
            view.settingsPanel.activePresetId = preset.id;
            view.menuBar.setPresets(presetManager.getAllPresets(), preset.id);
        }
        return;
    }

    // Panels handle their own events
    if (view.settingsPanel.handleEvent(e)) {
        if (view.settingsPanel.promptFieldActive() ||
            view.settingsPanel.seedInputActive || view.settingsPanel.sizeInputActive() ||
            view.settingsPanel.colourInputActive()) {
            view.llmBar.instructionArea.setActive(false);
        }
        // Generate / Edit Image is the rail's primary action.
        if (view.settingsPanel.generateRequested) {
            view.settingsPanel.generateRequested = false;
            launchGeneration(view);
        }
        // Recolour is a button of the rail too (the Edit card): read here, where
        // its click is handled, not after an event of the result panel.
        if (view.settingsPanel.recolourRequested) {
            view.settingsPanel.recolourRequested = false;
            launchRecolour(view);
        }
        return;
    }

    // The keys of the gallery (arrows, Home, End) stay with a text field that
    // has the focus, and with an open list.
    const auto& rail = view.settingsPanel;
    const bool galleryKey = e.type == sf::Event::KeyPressed && ResultPanel::isGalleryKey(e.key.code);
    const bool keysTaken  = rail.promptFieldActive() || view.llmBar.instructionArea.isActive()
                            || rail.seedInputActive || rail.sizeInputActive() || rail.colourInputActive()
                            || rail.activeLoraScaleIdx >= 0 || rail.showModelDropdown || rail.showLoraPanel
                            || view.menuBar.showPresetDropdown || view.menuBar.showSaveModal;
    if (!(galleryKey && keysTaken) && view.resultPanel.handleEvent(e)) {
        // Deselect: unselect the image, nothing else. An editing source and its
        // mask stay (the × of the EDITING SOURCE card is what leaves Edit).
        if (view.resultPanel.deselectRequested) {
            view.resultPanel.deselectRequested = false;
            selectGalleryImage(view, -1);
        }
        const std::string selectedPath = view.resultPanel.getSelectedImagePath();
        if (!selectedPath.empty() && selectedPath != view.resultPanel.displayedImagePath) {
            // The user moved on to another image: the last run's failure banner
            // no longer describes what is on screen.
            if (!view.resultPanel.generating)
                view.resultPanel.generationFailed.store(false);
            selectGalleryImage(view, view.resultPanel.selectedIndex);
        }
        // "Edit" on a result attaches it as the input image in-place → img2img.
        if (view.resultPanel.improveRequested) {
            view.resultPanel.improveRequested = false;
            const std::string src = view.resultPanel.displayedImagePath;
            if (!src.empty()) {
                view.settingsPanel.generationParams.initImagePath = src;
                // The Edit runs at the source's size: the SIZE card says which.
                const auto shown = view.resultPanel.resultTexture.getSize();
                view.settingsPanel.editSourceSize = {static_cast<int>(shown.x), static_cast<int>(shown.y)};
                if (view.settingsPanel.generationParams.strength <= 0.f
                    || view.settingsPanel.generationParams.strength >= 1.f)
                    view.settingsPanel.generationParams.strength = 0.5f;
            }
        }
        if (view.resultPanel.reuseRequested) {
            view.resultPanel.reuseRequested = false;
            reuseImageSettings(view);
        }
        if (view.resultPanel.upscaleRequested) {
            view.resultPanel.upscaleRequested = false;
            launchUpscale(view);
        }
        // An upscaler chosen in the list: kept in the config, for the Upscale
        // button and the hires mode "Upscaler" alike. A run under way keeps
        // the one it started with.
        if (const int picked = view.resultPanel.upscalerPicked; picked >= 0) {
            view.resultPanel.upscalerPicked = -1;
            if (static_cast<std::size_t>(picked) < upscalers_.size()
                && upscalers_[static_cast<std::size_t>(picked)].id != config.upscalerId) {
                config.upscalerId = upscalers_[static_cast<std::size_t>(picked)].id;
                config.save(platform::appPath("config.json"));
                showUpscalerInUse(view);
                Logger::info("Upscaler: " + upscalers_[static_cast<std::size_t>(picked)].name + " ("
                             + config.upscalerId + ") chosen");
            }
        }
        if (view.resultPanel.detailRequested) {
            view.resultPanel.detailRequested = false;
            launchDetail(view);
        }
        if (view.resultPanel.sheetRequested) {
            view.resultPanel.sheetRequested = false;
            launchSheet(view);
        }
        if (view.resultPanel.deleteRequested) {
            view.resultPanel.deleteRequested = false;
            const std::filesystem::path selected = view.resultPanel.getSelectedImagePath();
            const std::string nextSelection =
                gallery::neighbourPath(view.resultPanel.gallery, view.resultPanel.selectedIndex);
            std::error_code ec2;
            const std::filesystem::path canonicalSelected = std::filesystem::weakly_canonical(selected, ec2);
            // The gallery is a flat scan of outputDir; only delete a direct child of it.
            if (gallery::isDirectChild(selected, outputDirOf(config))) {
                const bool removed = std::filesystem::remove(canonicalSelected, ec2);
                if (ec2)
                    Logger::error("Could not delete '" + canonicalSelected.string() + "': " + ec2.message());
                else if (removed)
                    Logger::info("Deleted image: " + canonicalSelected.string());
                // Deleting the img2img source: leave edit mode rather than keep a
                // dangling init path (the pipeline would silently run txt2img).
                auto& initPath = view.settingsPanel.generationParams.initImagePath;
                if (!initPath.empty()) {
                    std::error_code ec3;
                    if (std::filesystem::weakly_canonical(initPath, ec3) == canonicalSelected
                        || !std::filesystem::exists(initPath, ec3))
                        initPath.clear();
                }
                refreshGallery(view, nextSelection);
            } else {
                Logger::info("Refusing to delete '" + selected.string()
                             + "': not a direct child of outputDir");
            }
        }
        if (view.resultPanel.cancelToken.exchange(false))
            generationThread_.request_stop();
        return;
    }

    if (view.llmBar.handleEvent(e)) {
        if (view.llmBar.instructionArea.isActive()) {
            view.settingsPanel.clearPromptFocus();
            view.settingsPanel.seedInputActive = false;
            view.settingsPanel.commitSizeFields();
            view.settingsPanel.commitColourFields();
        }
        if (view.llmBar.enhanceRequested && !view.llmBar.enhancing) {
            view.llmBar.enhanceRequested = false;
            if (generationThread_.joinable()) {
                // Refused while a run is alive (the bar draws it disabled):
                // loading the LLM now would take the VRAM the run is using.
            } else if (llmParked_ && !enhancer->isAvailable()) {
                // Unloaded for an earlier generation: load, then enhance.
                view.llmBar.lastError.clear();
                enhanceAfterLoad_ = true;
                if (!llmLoadFuture.valid()) {
                    // The image model is still cached from that generation; the
                    // LLM loaded next to it spilled into shared GPU memory and
                    // an Enhance took 11-32 s after an SDXL run (QA pass 5). It
                    // goes first; the next Generate reloads it. No generation
                    // thread is alive here (checked above), so nothing uses it.
                    sd::releaseLoadedModels();
                    startLlmLoad(config.promptEnhancer.modelDir);
                }
            } else {
                launchEnhancement(view);
            }
        }
        return;
    }
}

// ── Update (async polling) ────────────────────────────────────────────────────

void ImageGeneratorController::update(ImageGeneratorView& view) {
    auto& sp = view.settingsPanel;
    auto& rp = view.resultPanel;

    // The PROMPT card opens in the form it was left in (Classic or Blocks).
    if (!promptFormRestored_) {
        sp.blocksMode       = config.promptBlocks;
        promptFormRestored_ = true;
    }

    // What is read from the disk to notice a change (the model list, the
    // ControlNet folder) is read once per second, not on every frame: from a
    // shared folder each read is a round trip. The first frame after the menu
    // is always due (update() is not called there).
    const auto now = std::chrono::steady_clock::now();
    const bool diskCheckDue = !lastDiskCheck_ || now - *lastDiskCheck_ >= std::chrono::seconds(1);
    if (diskCheckDue) lastDiskCheck_ = now;

    // Auto-detect new imports by watching the registry file mtime
    if (diskCheckDue) {
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(importedRegistryPath(), ec);
        if (!ec && mtime != lastRegistryMtime_) {
            modelsDirty = true;
            lastRegistryMtime_ = mtime;
        }
    }

    // Populate the model list from the imported-model registry before applying
    // model-specific defaults, so a valid model is selected on first open.
    if (modelsDirty) {
        const std::string previousId = sp.currentModel() ? sp.currentModel()->id : std::string{};
        sp.models.clear();
        const auto readStart = std::chrono::steady_clock::now();
        ImportedModelRegistry reg(importedRegistryPath());
        Logger::info("Model list read in "
                     + std::to_string(std::chrono::duration_cast<std::chrono::milliseconds>(
                                          std::chrono::steady_clock::now() - readStart).count())
                     + " ms");
        sp.unavailableModels.clear();
        for (const auto& gone : reg.missing())
            sp.unavailableModels.push_back(gone.name);
        // Most recently imported first: a fresh (re-)import leads the dropdown and
        // is the default selection on a first open.
        for (const auto& model : reg.listNewestFirst()) {
            SettingsPanel::ModelEntry entry;
            entry.id           = model.id;
            entry.displayName  = model.name;
            entry.path         = model.onnxPath.string();
            entry.type         = modelTypeFromArch(model.arch);
            entry.capabilities = model.capabilities;
            Logger::info("Model '" + entry.displayName + "' capabilities:"
                         " vae_encoder=" + (entry.capabilities.vaeEncoderAvailable ? "yes" : "no")
                         + " lora=" + (entry.capabilities.loraCompatible ? "yes" : "no")
                         + " hires=" + (entry.capabilities.hiresCapable ? "yes" : "no")
                         + " pixel_hires=" + (entry.capabilities.pixelHiresCapable ? "yes" : "no"));
            sp.models.push_back(std::move(entry));
        }
        // Keep the current selection when the same model is still present (a
        // Settings save or a new import must not jump back to the first model
        // and reset steps/CFG). Only a genuinely different selection re-applies
        // the model defaults.
        int keepIdx = -1;
        if (viewInitialized && !previousId.empty()) {
            for (int i = 0; i < static_cast<int>(sp.models.size()); ++i)
                if (sp.models[static_cast<size_t>(i)].id == previousId) { keepIdx = i; break; }
        }
        sp.showModelDropdown = false;
        if (keepIdx >= 0) {
            sp.selectedModelIdx = keepIdx;
            lastModelIdx        = keepIdx;
            cachedModelType_    = sp.currentModelType();
            dslDirty_           = true;
        } else {
            // First open (or the selected model is gone): come back on the model
            // of the last session when it is still registered, else the first.
            // viewInitialized stays false so the model defaults are applied.
            sp.selectedModelIdx = 0;
            if (previousId.empty()) {
                for (int i = 0; i < static_cast<int>(sp.models.size()); ++i)
                    if (sp.models[static_cast<size_t>(i)].id == config.lastModelId) {
                        sp.selectedModelIdx = i;
                        break;
                    }
            }
            viewInitialized = false;
            lastModelIdx = -1;
        }
        modelsDirty = false;
    }

    // Apply model defaults on first open or model change
    if (!viewInitialized || sp.selectedModelIdx != lastModelIdx) {
        // Seed the prompt fields from the model defaults once. Typed text always
        // wins; and the seeding only "counts" once a model actually exists, so on
        // a first launch with an empty registry the first imported model still
        // seeds its default prompts.
        const bool seedPrompts = !promptsInitialized_
                                 && sp.positiveText().empty()
                                 && sp.negativeArea.getText().empty();
        applyModelDefaults(view, /*applyPromptDefaults=*/seedPrompts);
        if (sp.currentModel() != nullptr || !seedPrompts)
            promptsInitialized_ = true;
        // The family of the model of before, known on a change by hand only
        // (not at the first open, nor after the list was read again).
        const std::optional<ModelType> familyBefore =
            viewInitialized ? std::optional<ModelType>(cachedModelType_) : std::nullopt;
        lastModelIdx     = sp.selectedModelIdx;
        viewInitialized  = true;
        cachedModelType_ = sp.currentModelType();
        dslDirty_        = true;
        // Portrait on SD 1.5 stays Portrait on SDXL; a typed size goes to the
        // new family's scale.
        sp.cancelSizeFields();
        fitSizeToModel(sp, familyBefore);
        refreshGallery(view);
    }

    // Remember the selection for the next launch. Written when it changes (by
    // the dropdown or by a preset), not at exit: a crash would lose it.
    if (const auto* selected = sp.currentModel();
        selected != nullptr && selected->id != config.lastModelId) {
        config.lastModelId = selected->id;
        config.save(platform::appPath("config.json"));
    }

    flushPendingThumbs(view);
    takeShownImage(view);

    // Poll async LLM load
    if (llmLoadFuture.valid()) {
        view.llmBar.llmLoading = true;
        if (llmLoadFuture.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
            std::shared_ptr<IPromptEnhancer> loaded = llmLoadFuture.get();
            if (llmNextDir_) {
                // Another folder was chosen meanwhile: this model is not the
                // one wanted. An empty folder leaves no LLM.
                const std::string next = std::move(*llmNextDir_);
                llmNextDir_.reset();
                loaded.reset();
                Logger::info("LLM load dropped: the folder changed while it was loading");
                startLlmLoad(next);
            }
            // Still loading when the folder asked for meanwhile was started.
            if (!llmLoadFuture.valid()) {
                view.llmBar.llmLoading = false;
                const bool usable  = loaded && loaded->isAvailable();
                const bool running = generationThread_.joinable();
                if (usable && running) {
                    // A generation started while the model was loading: do not keep
                    // it next to the image model (see parkLlm()).
                    loaded.reset();
                    llmParked_ = true;
                    Logger::info("LLM load finished during a generation: unloaded again");
                } else if (usable) {
                    enhancer   = std::move(loaded);
                    llmParked_ = false;
                } else {
                    enhancer = std::make_shared<NullPromptEnhancer>();
                    // A failed reload keeps the bar, so the reason stays visible and
                    // Enhance can be tried again; a failed first load hides it as before.
                    llmParked_ = llmParked_ && enhanceAfterLoad_;
                }
                if (enhanceAfterLoad_) {
                    enhanceAfterLoad_ = false;
                    if (enhancer->isAvailable()) {
                        launchEnhancement(view);
                    } else {
                        view.llmBar.lastError = running
                            ? "a generation started first, try again when it is done"
                            : "the language model could not be loaded";
                        Logger::error("Prompt enhancement failed: " + view.llmBar.lastError);
                    }
                }
            }
        }
    }
    view.llmBar.promptEnhancerAvailable =
        !view.llmBar.llmLoading && (enhancer->isAvailable() || llmParked_);
    view.llmBar.generationBusy = generationThread_.joinable();
    view.llmBar.promptInBlocks = view.settingsPanel.blocksMode;
    view.settingsModal.llmLoading       = view.llmBar.llmLoading;
    syncEnvRow(view.settingsModal);

    // Poll async folder browse
    if (const auto picked = folderDialog_.poll(); picked && !picked->empty()) {
        if (auto* field = view.settingsModal.browseField(browseTarget))
            field->setText(*picked);
    }

    // Scan LoRA directory: at the start, when the settings are saved, and when
    // the folder's files change (a LoRA trained in the app, a file copied in).
    if (diskCheckDue) {
        std::string stamp = lora_catalog::stamp(platform::appPath(config.loraBaseDir));
        if (stamp != loraDirStamp_) {
            loraDirStamp_ = std::move(stamp);
            lorasDirty    = true;
        }
    }
    if (lorasDirty) {
        // The files that can be a LoRA, with the family of each from its header
        // alone: the list shows those of the selected model's family. A
        // checkpoint or a file too large to be a LoRA is not offered: ticking
        // it would read it whole into memory.
        const lora_catalog::Catalog loras = lora_catalog::scan(platform::appPath(config.loraBaseDir));
        for (const auto& skipped : loras.skipped)
            Logger::info("LoRA folder: " + skipped.file + " is not listed (" + skipped.reason + ")");
        // A tick and a strength follow their file: a file that is still there
        // keeps them, a new one starts unticked at 1.0.
        const std::vector<std::string>   filesBefore  = std::move(sp.availableLoras);
        const std::vector<bool>          tickedBefore = std::move(sp.loraSelected);
        const std::vector<float>         scalesBefore = std::move(sp.loraScales);
        std::vector<SingleLineTextField> fieldsBefore = std::move(sp.loraScaleFields);
        sp.availableLoras.clear();
        sp.loraFamilies.clear();
        sp.loraWords.clear();
        sp.loraWordsOpen = -1;   // an index of the list before
        for (const auto& lora : loras.loras) {
            sp.availableLoras.push_back(lora.path);
            sp.loraWords.push_back(lora.words);
            sp.loraFamilies.push_back(
                  lora.family == lora_catalog::Family::Sdxl ? SettingsPanel::kLoraFamilySdxl
                : lora.family == lora_catalog::Family::Sd15 ? SettingsPanel::kLoraFamilySd15
                :                                             SettingsPanel::kLoraFamilyUnknown);
        }
        sp.loraSelected.assign(sp.availableLoras.size(), false);
        sp.loraScales.assign(sp.availableLoras.size(), 1.0f);
        sp.loraScaleFields.assign(sp.availableLoras.size(), SettingsPanel::newLoraScaleField());
        const std::vector<std::size_t> from = lora_catalog::carriedFrom(filesBefore, sp.availableLoras);
        for (std::size_t i = 0; i < from.size(); ++i) {
            const std::size_t old = from[i];
            if (old == lora_catalog::kNotCarried || old >= tickedBefore.size() || old >= scalesBefore.size()
                || old >= fieldsBefore.size())
                continue;
            sp.loraSelected[i]    = tickedBefore[old];
            sp.loraScales[i]      = scalesBefore[old];
            sp.loraScaleFields[i] = std::move(fieldsBefore[old]);
        }
        sp.activeLoraScaleIdx = -1;

        // The upscalers, on the same occasions.
        upscalers_ = upscale::scan(platform::appPath(config.upscalerDir));
        const upscale::UpscalerInfo* upscaler = upscale::select(upscalers_, config.upscalerId);
        rp.upscalerChoices.clear();
        for (const auto& one : upscalers_) rp.upscalerChoices.push_back({one.name, one.description});
        rp.showUpscalerList = false;
        showUpscalerInUse(view);
        rp.upscaleScale = rp.upscaleMaxScale;
        Logger::info(upscaler
            ? "Upscaler: " + upscaler->name + " (" + upscaler->id + "), "
                  + std::to_string(upscalers_.size()) + " in " + config.upscalerDir
            : "Upscaler: none in " + config.upscalerDir);
        // The ControlNets, on the same occasions.
        controlNetsDirty_ = true;
        lorasDirty = false;
    }
    // "Try it" of the Train screen, now that the models and the LoRAs are read.
    if (pendingTry_ && !modelsDirty) {
        const PendingTry asked = *pendingTry_;
        pendingTry_.reset();
        // The model: selected as by hand, so the change below (next frame)
        // gives it its own steps and guidance.
        for (std::size_t i = 0; i < sp.models.size(); ++i)
            if (sp.models[i].id == asked.modelId) sp.selectedModelIdx = static_cast<int>(i);
        const auto name = std::filesystem::path(asked.loraFile).filename();
        bool ticked = false;
        for (std::size_t i = 0; i < sp.availableLoras.size() && i < sp.loraSelected.size()
                                && i < sp.loraScales.size() && i < sp.loraScaleFields.size(); ++i) {
            if (std::filesystem::path(sp.availableLoras[i]).filename() != name) continue;
            sp.loraSelected[i]    = true;
            sp.loraScales[i]      = 1.0f;
            sp.loraScaleFields[i] = SettingsPanel::newLoraScaleField();
            ticked = true;
        }
        if (!ticked) Logger::warn("Try it: " + asked.loraFile + " is not in the LoRA list");
        // The trigger word, as an edit Ctrl+Z takes back. In Blocks: the first block.
        MultiLineTextArea& area = sp.blocksMode ? sp.blockAreas[0] : sp.positiveArea;
        const std::string  now  = area.getText();
        const std::string  with = train::withTriggerWord(now, asked.trigger);
        if (with != now) area.replaceTextUndoable(with);
        sp.activePresetId.clear();
        dslDirty_ = true;
    }
    // The ControlNets: also when the folder itself changes, which is what an
    // import from the window does when it moves the finished ControlNet in
    // (docs/import.md). The card keeps its ControlNet by id.
    if (diskCheckDue) {
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(platform::appPath(config.controlnetDir), ec);
        if (!ec && mtime != lastControlNetDirMtime_) {
            controlNetsDirty_      = true;
            lastControlNetDirMtime_ = mtime;
        }
    }
    if (controlNetsDirty_) {
        controlNets_ = controlnet::scan(platform::appPath(config.controlnetDir));
        controlListKey_.clear();
        Logger::info("ControlNet: " + std::to_string(controlNets_.size()) + " in " + config.controlnetDir);
        // The detectors, on the same occasions.
        detectors_ = detect::scan(platform::appPath(config.detectorDir));
        view.settingsPanel.poseDetectors.clear();
        view.settingsPanel.depthDetectors.clear();
        for (const auto& d : detectors_.detectors)
            (d.task == detect::Task::Pose ? view.settingsPanel.poseDetectors
                                          : view.settingsPanel.depthDetectors).push_back({d.id, d.name});
        for (const auto& r : detectors_.rejected) Logger::warn("Detector not usable: " + r.reason);
        Logger::info("Detectors: " + std::to_string(detectors_.detectors.size()) + " in " + config.detectorDir);
        refreshDetailAvailability(view);   // it depends on the pose detector
        controlPreviewKey_.clear();
        controlNetsDirty_ = false;
    }

    // Collect enhancement result — merge LLM patch into original DSL
    if (view.llmBar.enhancing && enhancementFuture_.valid() &&
        enhancementFuture_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        const LLMResponse result = enhancementFuture_.get();
        // The answer replaces the positive text it was made from; what was typed
        // while the model was running is kept. A failure changes nothing and is
        // shown in the bar.
        if (enhanceStop_.source.stop_requested()) {
            // Stopped by a Generate (see parkLlm()): not an error, and an answer
            // that still came through is not applied behind the run's back.
        } else if (sp.blocksMode) {
            // The prompt was put in blocks while the model ran: the answer is one
            // text and has no block to go to.
            Logger::info("Enhance: answer not applied, the prompt is now in blocks");
        } else if (const auto texts = llm::applyEnhancement(enhanceLaunchPositive_,
                                                     sp.positiveArea.getText(),
                                                     sp.negativeArea.getText(), result,
                                                     enhanceLastRewrite_,
                                                     enhanceModelNegatives_)) {
            enhanceLastRewrite_    = result.prompt;
            enhanceModelNegatives_ = texts->modelNegatives;
            for (const auto& d : texts->droppedNegatives)
                Logger::info("Enhance: negative left out (sentence or subject): " + d);
            // Undoable: Ctrl+Z in a field brings back its text from before.
            sp.positiveArea.replaceTextUndoable(texts->positive);
            sp.negativeArea.replaceTextUndoable(texts->negative);
        } else {
            view.llmBar.lastError = result.error.empty() ? "unknown error" : result.error;
            Logger::error("Prompt enhancement failed: " + view.llmBar.lastError);
        }
        view.llmBar.enhancing = false;
    }

    // A file added to or removed from the output folder by something else (a
    // headless run, a copy by hand): the gallery follows within a second, where
    // it waited for the next run or delete (QA pass 16, I7). The folder's own
    // time changes when an entry is added, removed or renamed.
    if (diskCheckDue) {
        std::error_code ec;
        const auto mtime = std::filesystem::last_write_time(outputDirOf(config), ec);
        if (!ec && mtime != lastOutputDirMtime_) galleryStale_ = true;
    }

    // Back from the menu: the output folder may have changed meanwhile. Not
    // while a run is alive: its end reads the folder again anyway.
    if (galleryStale_ && !generationThread_.joinable()) {
        galleryStale_ = false;
        refreshGallery(view);
    }

    // Collect generation result — also joins cancelled threads once they finish
    if (generationThread_.joinable() && rp.generationDone.load()) {
        generationThread_.join(); // instant: thread already set done before returning
        rp.generationDone.store(false);

        const bool succeeded = rp.generating && !rp.generationFailed.load(); // generating is false when user cancelled
        rp.generating = false;
        rp.detailing  = false;
        // The sheet is made: its marks have served. A sheet that failed keeps them.
        if (rp.composingSheet && succeeded) rp.markedPaths.clear();
        rp.composingSheet = false;
        // A failed or cancelled batch may still have saved its earlier images:
        // rescan either way, but only jump to the new image on success.
        // (A failed or cancelled upscale goes back to its source image.)
        // A generation stopped part-way shows the last image it wrote: without
        // it the image of before stayed selected, the sheet of another batch
        // for one. With none written: the image shown before the run.
        if (!succeeded && !batchBasePath_.empty()) {
            const std::string written = gallery::lastWrittenBatchImage(batchBasePath_, batchTotal_);
            if (!written.empty()) reselectOnFailure_ = written;
        }
        batchBasePath_.clear();
        refreshGallery(view, succeeded ? rp.lastImagePath : reselectOnFailure_);
        reselectOnFailure_.clear();
    }

    view.menuBar.gpuMemory = gpuMemory_.latest();
    view.settingsPanel.gpuTotalMb = view.menuBar.gpuMemory.detected ? view.menuBar.gpuMemory.totalMb : 0;
    // With no image model of ours loaded, what the card holds is the other
    // programs: kept for the "does the hires upscaler fit" question.
    // The reading itself changes once per second: asked at the same pace.
    if (diskCheckDue && !generationThread_.joinable() && view.menuBar.gpuMemory.detected
        && sd::noModelLoaded())
        gpuOtherUsedMb_ = view.menuBar.gpuMemory.usedMb;

    // Reflect the pipeline state on the Generate button: busy while the thread is
    // alive; "cancelling" once the user cancelled but the thread is still winding down.
    sp.generateBusy       = generationThread_.joinable();

    // img2img needs the model's VAE encoder. Without one the pipeline would run
    // plain txt2img while the UI says "Edit Image": disable Edit and leave edit
    // mode (e.g. after switching to such a model with a source attached).
    rp.editAvailable = sp.currentModel() == nullptr || sp.currentModelVaeEncoderAvailable();
    if (!rp.editAvailable && !sp.generationParams.initImagePath.empty()) {
        Logger::info("Selected model has no VAE encoder: leaving edit mode.");
        sp.generationParams.initImagePath.clear();
    }
    sp.generateCancelling = sp.generateBusy && !rp.generating;

    // Inpainting mask: it belongs to the Edit source. A new source (or none)
    // starts without a mask and with the brush off; the mask is drawn, and can
    // be painted, only while that source is the image shown.
    {
        const std::string& source = sp.generationParams.initImagePath;
        if (source != maskSourcePath_) {
            maskSourcePath_ = source;
            rp.maskCanvas.reset(0, 0);
            sp.maskToolOn = false;
            sp.generationParams.extend = {};   // an extension is of that source too
        }
        // Not while the picture on screen is still the one before (resultPending):
        // the mask is painted on the source itself.
        const bool sourceShown = !source.empty() && rp.resultLoaded && !rp.resultPending
                                 && rp.displayedImagePath == source;
        if (sourceShown && !rp.maskCanvas.hasCanvas()) {
            const auto size = rp.resultTexture.getSize();
            const auto [mw, mh] = inpaint::MaskCanvas::sizeFor(static_cast<int>(size.x),
                                                               static_cast<int>(size.y));
            rp.maskCanvas.reset(mw, mh);
        }
        if (sp.maskClearRequested) {
            sp.maskClearRequested = false;
            rp.maskCanvas.clear();
        }
        updateControlNetCard(view);
        rp.maskShown       = sourceShown;
        rp.maskMode        = sourceShown && sp.maskToolOn && !rp.generating;
        rp.maskBrush       = sp.maskBrush;
        sp.maskPainted     = !rp.maskCanvas.empty();
        sp.maskSourceShown = sourceShown;
    }

    // The preset list of the menu bar: a copy, taken again only when the list
    // or the active preset changed (it was copied whole, prompts included, on
    // every frame).
    if (!menuPresetsRevision_ || *menuPresetsRevision_ != presetManager.revision()
        || menuActivePreset_ != sp.activePresetId) {
        menuPresetsRevision_ = presetManager.revision();
        menuActivePreset_    = sp.activePresetId;
        view.menuBar.setPresets(presetManager.getAllPresets(), sp.activePresetId);
    }

    // The form of the PROMPT card is kept across restarts, written when it
    // changes (the switch, a preset, Reuse).
    if (sp.blocksMode != config.promptBlocks) {
        config.promptBlocks = sp.blocksMode;
        config.save(platform::appPath("config.json"));
    }

    // Update DSL-derived display state (chips, compiled preview, token count)
    // every frame. Re-parse only when text or model actually changed; the
    // positive text is the blocks joined when the prompt is in blocks.
    const std::string  posText = sp.positiveText();
    const std::string& negText = sp.negativeArea.getText();
    // The REGIONS card as one text: its count follows it and the prompt.
    std::string regionKey;
    if (sp.regionsOn) {
        const region::Card card = sp.regionCard();
        regionKey = region::layoutId(card.layout);
        for (const std::string& text : card.texts) regionKey += '\n' + text;
    }
    if (dslDirty_ || posText != lastPositiveText_ || negText != lastNegativeText_ || regionKey != lastRegionKey_) {
        lastPositiveText_ = posText;
        lastNegativeText_ = negText;
        lastRegionKey_    = regionKey;
        dslDirty_         = false;

        sp.currentDsl = sp.promptDsl();
        // What the text encoder will get: the model's quality boosters included,
        // and BREAK between blocks when a prompt in blocks needs several chunks.
        const auto* selected = sp.currentModel();
        const std::string modelKey = selected ? selected->id : std::string{};
        const auto defaults = config.modelConfigs.find(modelKey);
        const std::string compiled = compilePositive(
            sp.currentDsl, defaults != config.modelConfigs.end() ? &defaults->second : nullptr);
        sp.compiledPreview = cachedModelType_ == ModelType::SD15 ? compiled : std::string{};

        // Token count, and the chunks the prompt is cut into. Without the
        // tokenizer files the count is not shown.
        if (const ClipTokenizer* tok = promptTokenizer()) {
            const auto st = prompt_tokens::stats(*tok, compiled, prompt_chunks::kMaxChunks);
            sp.promptTokens = st.tokens; sp.promptChunks = st.chunks; sp.promptDropped = st.dropped;
        } else {
            sp.promptTokens = -1;
        }

        // The REGIONS card: the longest of its texts as the text encoder gets
        // it, the prompt after it (region::textOf).
        sp.regionTokens = -1;
        if (const ClipTokenizer* tok = promptTokenizer(); tok && sp.regionsOn) {
            for (const region::Region& r : region::fromCard(compiledRegionCard(sp, cachedModelType_))) {
                const auto st = prompt_tokens::stats(*tok, region::textOf(compiled, r), prompt_chunks::kMaxChunks);
                if (st.tokens <= sp.regionTokens) continue;
                sp.regionTokens = st.tokens; sp.regionChunks = st.chunks; sp.regionDropped = st.dropped;
            }
        }
    }
}
