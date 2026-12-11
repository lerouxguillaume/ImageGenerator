#pragma once
#include <chrono>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <stop_token>
#include <thread>
#include <SFML/Graphics.hpp>
#include "../config/AppConfig.hpp"
#include "../controlnet/ControlNetCatalog.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "ControlPreviewWorker.hpp"
#include "../job/DialogTask.hpp"
#include "../enum/enums.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/WorkQueue.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../import/PythonEnvSwitch.hpp"
#include "../llm/IPromptEnhancer.hpp"
#include "../llm/PromptEnhancerFactory.hpp"
#include "../prompt/ClipTokenizer.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../presets/PresetManager.hpp"
#include "../train/EpochSheet.hpp"
#include "../views/ImageGeneratorView.hpp"
#include "../job/GenerationService.hpp"
#include "../job/JobRunner.hpp"
#include "../models/ModelSelection.hpp"
#include "MenuController.hpp"

class ImageGeneratorController {
public:
    explicit ImageGeneratorController(AppConfig& cfg)
        : config(cfg)
        , presetManager(platform::appPath("presets.json"))
        , enhancer(std::make_shared<NullPromptEnhancer>())
    {
        if (!config.promptEnhancer.modelDir.empty())
            startLlmLoad(config.promptEnhancer.modelDir);
    }

    void handleEvent(const sf::Event& event, sf::RenderWindow& win,
                     ImageGeneratorView& screen, AppScreen& appScreen);

    void update(ImageGeneratorView& screen);

    // A LoRA training needs the whole card: the image model kept loaded and
    // the LLM are given back (the next generation, the next Enhance load them
    // again). false, and nothing done, while a generation is running.
    bool giveBackModels();
    // What the sheet of the epochs (Train screen) takes from this screen for
    // an image made with the model of that id: train::sheetParams has the rule.
    // The pointer it holds is into `config`: to be used at once.
    train::SheetBasis sheetBasis(ImageGeneratorView& view, const std::string& modelId);
    // "Try it" of the Train screen, for the next time this screen is shown:
    // the model of that id selected, the LoRA of that file name ticked at 1.0
    // (the other ticks stay), the trigger word put first in the prompt when it
    // is not in it. Done in update(), once the lists are read.
    void tryLora(const std::string& modelId, const std::string& loraFile, const std::string& trigger);

private:
    // ── Settings helpers ──────────────────────────────────────────────────────
    void openSettings(ImageGeneratorView& view);
    void saveSettings(ImageGeneratorView& view);

    // ── Model defaults ────────────────────────────────────────────────────────
    // applyPromptDefaults=true seeds the prompt fields from the model's defaults
    // (first open only); false preserves whatever the user has typed (every
    // subsequent model change / registry repopulation).
    void applyModelDefaults(ImageGeneratorView& view, bool applyPromptDefaults);
    // What follows a change of the selected model (its defaults, the size,
    // the prompt compiled again), as models::Selection's change says.
    void onModelChange(ImageGeneratorView& view, const models::Change& change);

    // ── LLM async load ────────────────────────────────────────────────────────
    void startLlmLoad(const std::string& modelDir);
    void parkLlm();

    // ── Generation ────────────────────────────────────────────────────────────
    // Where the upscaler of the hires mode "Upscaler" runs. Ask: on the GPU when
    // it is expected to fit next to the SD model, else the user is asked (the
    // generation starts again with their answer).
    enum class HiresUpscalerRoute { Ask, Cpu, Pixel };
    void launchGeneration(ImageGeneratorView& view,
                          HiresUpscalerRoute route = HiresUpscalerRoute::Ask);
    // The output folder before a job: true when it cannot be used, with the
    // banner shown and the log line (`what`: the job, "Upscale").
    bool outputDirRefused(const char* what);
    // The start of a job, the same for the five: the result panel leaves the
    // image shown for the progress box, `imageOnSuccess` is shown when the job
    // is done, and the job runs on runner_.
    void beginJob(ImageGeneratorView& view, std::string imageOnSuccess, jobs::Job job);
    // "Upscale" on the shown image: a new, larger file.
    void launchUpscale(ImageGeneratorView& view);
    // The upscaler in use (config.upscalerId among upscalers_) told to the two
    // panels: the button, its list, the scale, the hires card's line.
    void showUpscalerInUse(ImageGeneratorView& view);
    void launchSheet(ImageGeneratorView& view);
    void launchRecolour(ImageGeneratorView& view);
    // "Detail" on the shown image: its faces redrawn, a new file.
    void launchDetail(ImageGeneratorView& view);
    void launchEnhancement(ImageGeneratorView& view);
    void refreshGallery(ImageGeneratorView& view, const std::string& preferredSelection = {});
    void selectGalleryImage(ImageGeneratorView& view, int index);
    void reuseImageSettings(ImageGeneratorView& view);
    void refreshDetailAvailability(ImageGeneratorView& view);
    const ClipTokenizer* promptTokenizer();

    // ── State ─────────────────────────────────────────────────────────────────
    AppConfig&                       config;
    PresetManager                    presetManager;
    GenerationService                generationService_;
    // Memory of the graphics card, read once per second on its own thread: the
    // meter of the top bar, the line of the settings window, the log lines at
    // the start of a generation or an upscale.
    gpu::GpuMemoryMonitor            gpuMemory_;
    std::shared_ptr<IPromptEnhancer> enhancer;
    bool                             modelsDirty     = true;
    bool                             lorasDirty      = true;
    struct PendingTry {
        std::string modelId, loraFile, trigger;
    };
    std::optional<PendingTry>        pendingTry_;   // tryLora(), until update() applies it
    // The upscalers of config.upscalerDir, rescanned with the LoRAs (at start and
    // when the settings are saved).
    std::vector<upscale::UpscalerInfo> upscalers_;
    // The ControlNets of config.controlnetDir, rescanned on the same occasions
    // and when the folder changes (an import from the window),
    // and what the CONTROLNET card was last filled / its preview last made for.
    std::vector<controlnet::Entry>   controlNets_;
    std::string                      controlListKey_;
    std::string                      controlPreviewKey_;
    // The detectors of config.detectorDir, rescanned with the ControlNets, and
    // the thread that makes the card's preview.
    detect::Catalog                  detectors_;
    ControlPreviewWorker             controlPreview_;
    // The ControlNet to select when the list is filled, per family ([0] SD 1.5,
    // [1] SDXL): the one of the card, of config.json, of Reuse, of a preset.
    std::string                      controlWantedId_[2];
    // An id from outside the card (its family is not looked up: the slot of
    // the other family finds no such ControlNet and takes its first one).
    void wantControlNet(const std::string& id) { controlWantedId_[0] = controlWantedId_[1] = id; }
    void putOnControlCard(SettingsPanel& sp, const controlnet::CardSettings& card);
    void applyPreset(ImageGeneratorView& view, const Preset& preset);
    bool                             controlCardRestored_ = false;
    void updateControlNetCard(ImageGeneratorView& view);
    // What the graphics card held the last time no image model of ours was
    // loaded: the other programs. -1 = never seen.
    std::int64_t                     gpuOtherUsedMb_ = -1;
    // Image to select again when the running job fails or is cancelled: the
    // source of an upscale. Empty for a generation (the newest image is shown).
    std::string                      reselectOnFailure_;
    // The generation that runs: its output path and its number of images, to
    // select the last image it wrote when it is cancelled or fails part-way
    // (gallery::lastWrittenBatchImage). Empty for any other job.
    std::string                      batchBasePath_;
    int                              batchTotal_ = 0;
    std::filesystem::file_time_type  lastRegistryMtime_ = {};
    // When the disk was last looked at for a change (update(), once per second).
    std::optional<std::chrono::steady_clock::time_point> lastDiskCheck_;
    // The preset list the menu bar holds: PresetManager::revision() and the
    // active preset when it was last given.
    std::optional<unsigned>          menuPresetsRevision_;
    std::string                      menuActivePreset_;
    // The ControlNet folder is watched the same way (an import adds a folder).
    std::filesystem::file_time_type  lastControlNetDirMtime_ = {};
    std::string                      loraDirStamp_;   // lora_catalog::stamp of the LoRA folder at the last look
    // The output folder's own time at the last scan of the gallery.
    std::filesystem::file_time_type  lastOutputDirMtime_ = {};
    bool                             controlNetsDirty_ = true;
    // Set on the way to the menu: the gallery is read again on the way back.
    bool                             galleryStale_     = false;
    // False until the output folder has been read once (and again after the
    // folder is changed in the settings): that read shows the newest image.
    bool                             galleryRead_      = false;
    bool                             promptsInitialized_ = false;  // prompts seeded from defaults once, at startup
    // The Edit source the inpainting mask of the result panel was painted on.
    std::string                      maskSourcePath_;
    std::string                      lastPositiveText_;
    std::string                      lastNegativeText_;
    std::string                      lastRegionKey_;   // the REGIONS card, for its token count
    bool                             dslDirty_        = true;
    // For the token count of the PROMPT card: sd::clipTokenizer(), taken at the first count.
    const ClipTokenizer*             promptTokenizer_ = nullptr;
    bool                             promptTokenizerFailed_ = false;
    // config.promptBlocks was given to the settings panel (once, at startup).
    bool                             promptFormRestored_    = false;

    // Async LLM model load
    std::future<std::unique_ptr<IPromptEnhancer>> llmLoadFuture;
    // A folder asked for while a load was running (empty: no LLM wanted). The
    // running load cannot be stopped and its future must not be written over
    // (that waits for it, on the UI thread): its result is dropped when it is
    // collected and this folder is loaded then. The newest request wins.
    std::optional<std::string> llmNextDir_;
    // The configured LLM is unloaded on purpose: a generation needs its VRAM
    // (see parkLlm()). The Enhance bar stays offered; the next Enhance reloads.
    bool llmParked_        = false;
    // Enhance was clicked while parked: start the enhancement once the load ends.
    bool enhanceAfterLoad_ = false;

    // Async LLM enhancement (owned — result polled in update())
    std::future<LLMResponse> enhancementFuture_;
    // Positive text the running enhancement was given: its answer rewrites this.
    std::string enhanceLaunchPositive_;
    // Positive answer of the last enhancement applied to the field (see
    // llm::applyEnhancement): what was typed since is kept by the next one.
    std::string enhanceLastRewrite_;
    // Negatives the enhancer added since the last new prompt (see
    // llm::applyEnhancement): removed when the next Enhance is on a new prompt.
    std::vector<std::string> enhanceModelNegatives_;
    // Declared AFTER the future on purpose: members are destroyed in reverse
    // order, so this requests stop before the future's destructor blocks on the
    // worker. Closing the app mid-enhance then waits for one token, not the run.
    struct StopOnDestroy {
        std::stop_source source;
        ~StopOnDestroy() { source.request_stop(); }
    } enhanceStop_;

    // The Generate screen's jobs, one at a time, and their status (shown by the
    // result panel). After generationService_, which its job uses: destroyed
    // (the job stopped and joined) before it.
    jobs::Runner runner_;

    // The OS dialogs, off the UI thread: the folder of the settings window and
    // the image of the CONTROLNET card.
    DialogTask<std::string> folderDialog_;

    // The Python packages of the import, changed from the Settings window
    // (docs/import.md, "The two states").
    PythonEnvSwitch  pythonEnvSwitch_{platform::localDataDir(),
                                      platform::executableDir() / "scripts" / "requirements_import.txt"};
    pyenv::SwitchRow envRow_;              // the row as last drawn: its buttons' actions
    bool             envConfirming_ = false;   // the first click on the install button was made
    void syncEnvRow(SettingsModal& m);
    void applyEnvRowAction(pyenv::RowAction action);
    DialogTask<std::string> imageDialog_;
    // The last control image chosen with the dialog, for the session (the
    // chooser opens on its folder again).
    std::string             lastControlPick_;
    // Field of the settings dialog the running browse fills in.
    SettingsModal::BrowseTarget browseTarget = SettingsModal::BrowseTarget::None;

    // Async thumbnail loading: decode + resize on a small fixed worker pool,
    // create the texture on the main thread (flushPendingThumbs, every frame).
    // The key carries the file time so a result for a file that changed since it
    // was queued is not attached to the new item.
    struct ThumbKey {
        std::string                     path;
        std::filesystem::file_time_type modified{};
    };
    gallery::WorkQueue<ThumbKey, sf::Image> thumbQueue_{thumbWorkerCount()};
    static unsigned thumbWorkerCount();
    void flushPendingThumbs(ImageGeneratorView& view);
    // The file rp.resultTexture holds, and its file time when it was decoded:
    // the same file selected again is not decoded again. Not always
    // rp.displayedImagePath: while rp.resultPending it is the image before.
    // The generation data of rp.displayedImagePath, read from the file once per
    // selection (recordOfShown): the Info column, whether Detail is offered,
    // Detail and Reuse all read it (gallery::readAnyRecord: another tool's
    // "parameters" text too, otherTool set; Detail refuses that one). Empty
    // for an image with neither.
    std::string                              shownRecordPath_;
    std::optional<gallery::GenerationRecord> shownRecord_;
    const std::optional<gallery::GenerationRecord>& recordOfShown(const ResultPanel& rp);
    std::string                     shownPath_;
    std::filesystem::file_time_type shownModified_{};
    // The picture of a newly selected image is decoded on this worker while the
    // one before stays on screen (rp.resultPending); the texture is made on the
    // main thread when it is ready (takeShownImage, every frame). One request
    // at a time: selecting again drops what was queued, and a result that is
    // no longer the one wanted (shownWanted_) is ignored.
    gallery::WorkQueue<ThumbKey, sf::Image> shownQueue_{1};
    ThumbKey shownWanted_;
    void takeShownImage(ImageGeneratorView& view);

};
