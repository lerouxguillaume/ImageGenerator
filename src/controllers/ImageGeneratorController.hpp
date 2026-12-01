#pragma once
#include <functional>
#include <future>
#include <memory>
#include <thread>
#include <SFML/Graphics.hpp>
#include "../config/AppConfig.hpp"
#include "../enum/enums.hpp"
#include "../llm/IPromptEnhancer.hpp"
#include "../llm/PromptEnhancerFactory.hpp"
#include "../presets/PresetManager.hpp"
#include "../views/ImageGeneratorView.hpp"
#include "GenerationService.hpp"
#include "MenuController.hpp"

class ImageGeneratorController {
public:
    explicit ImageGeneratorController(AppConfig& cfg)
        : config(cfg)
        , enhancer(std::make_shared<NullPromptEnhancer>())
    {
        if (!config.promptEnhancer.modelDir.empty())
            startLlmLoad(config.promptEnhancer.modelDir);
    }

    void handleEvent(const sf::Event& event, sf::RenderWindow& win,
                     ImageGeneratorView& screen, AppScreen& appScreen);

    void update(ImageGeneratorView& screen);

private:
    // ── Settings helpers ──────────────────────────────────────────────────────
    void openSettings(ImageGeneratorView& view);
    void saveSettings(ImageGeneratorView& view);

    // ── Model defaults ────────────────────────────────────────────────────────
    // applyPromptDefaults=true seeds the prompt fields from the model's defaults
    // (first open only); false preserves whatever the user has typed (every
    // subsequent model change / registry repopulation).
    void applyModelDefaults(ImageGeneratorView& view, bool applyPromptDefaults);

    // ── LLM async load ────────────────────────────────────────────────────────
    void startLlmLoad(const std::string& modelDir);

    // ── Generation ────────────────────────────────────────────────────────────
    void launchGeneration(ImageGeneratorView& view);
    void startGenerationTask(ImageGeneratorView& view,
                             std::function<void(std::stop_token)> task);
    void launchEnhancement(ImageGeneratorView& view);
    void refreshGallery(ImageGeneratorView& view, const std::string& preferredSelection = {});
    void selectGalleryImage(ImageGeneratorView& view, int index);

    // ── State ─────────────────────────────────────────────────────────────────
    AppConfig&                       config;
    PresetManager                    presetManager;
    GenerationService                generationService_;
    std::shared_ptr<IPromptEnhancer> enhancer;
    bool                             modelsDirty     = true;
    bool                             lorasDirty      = true;
    std::filesystem::file_time_type  lastRegistryMtime_ = {};
    bool                             viewInitialized = false;
    bool                             promptsInitialized_ = false;  // prompts seeded from defaults once, at startup
    int                              lastModelIdx     = -1;
    ModelType                        cachedModelType_ = ModelType::SDXL;
    std::string                      lastPositiveText_;
    std::string                      lastNegativeText_;
    bool                             dslDirty_        = true;

    // Async LLM model load
    std::future<std::unique_ptr<IPromptEnhancer>> llmLoadFuture;

    // Async LLM enhancement (owned — result polled in update())
    std::future<LLMResponse> enhancementFuture_;

    // Generation thread (jthread: auto-requests-stop + joins on destruction/reassignment)
    std::jthread generationThread_;

    // Async folder browser
    enum class BrowseTarget { OutputDir, LlmDir, LoraDir };
    std::future<std::string> browseFuture;
    BrowseTarget             browseTarget = BrowseTarget::OutputDir;

    // Async thumbnail loading (load+resize on background thread, create texture on main thread)
    struct PendingThumb {
        std::string            path;
        std::future<sf::Image> imageFuture;
    };
    std::vector<PendingThumb> pendingThumbs_;
    void flushPendingThumbs(ImageGeneratorView& view);

};
