#pragma once
#include <atomic>
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>
#include "../../portraits/PortraitGeneratorAi.hpp"  // GenerationParams, LoraEntry
#include "../../prompt/Prompt.hpp"
#include "../../enum/enums.hpp"
#include "../../import/ImportedModelRegistry.hpp"   // ModelCapabilities
#include "MultiLineTextArea.hpp"
#include "../SliderTypes.hpp"

// Left panel: model selector, LoRA panel, prompts, sliders, seed input.
// Owns its own rendering and all input handling for this region.
class SettingsPanel {
public:
    // ── Prompt fields ─────────────────────────────────────────────────────────
    MultiLineTextArea positiveArea{2000};
    MultiLineTextArea negativeArea{2000, 3};

    // ── Generation parameters ─────────────────────────────────────────────────
    GenerationParams generationParams;

    // ── Model selection ───────────────────────────────────────────────────────
    // Single source of truth for the model list, populated by the controller
    // from ImportedModelRegistry. Persisted references (presets, modelConfigs)
    // key on ModelEntry::id — the stable id, never the display name.
    struct ModelEntry {
        std::string       id;           // stable id == folder name under models/imported/<id>/
        std::string       displayName;  // shown in the UI
        std::string       path;         // onnx directory path (see getSelectedModelDir)
        ModelType         type = ModelType::SD15;
        ModelCapabilities capabilities;
    };
    std::vector<ModelEntry> models;
    // Display names of registered models whose folder is missing: not in
    // `models`, named in a note on the Model card. Set by the controller.
    std::vector<std::string> unavailableModels;
    int  selectedModelIdx = 0;
    bool showModelDropdown = false;
    std::string activePresetId; // empty when no preset is active

    // Returns the selected entry, or nullptr when no model is available.
    const ModelEntry* currentModel() const {
        const auto idx = static_cast<size_t>(selectedModelIdx);
        return idx < models.size() ? &models[idx] : nullptr;
    }
    bool currentModelVaeEncoderAvailable() const {
        const auto* m = currentModel();
        return !m || m->capabilities.vaeEncoderAvailable;
    }
    bool currentModelLoraCompatible() const {
        const auto* m = currentModel();
        return !m || m->capabilities.loraCompatible;
    }
    // No model selected → not hires-capable (unlike the flags above, whose
    // "true when absent" default is the legacy-preserving choice).
    bool currentModelHiresCapable() const {
        const auto* m = currentModel();
        return m && m->capabilities.hiresCapable;
    }
    // Pixel-mode hires needs a dynamic-shape VAE encoder. False when absent, same
    // as hiresCapable — a static-encoder model must use latent-mode hires.
    bool currentModelPixelHiresCapable() const {
        const auto* m = currentModel();
        return m && m->capabilities.pixelHiresCapable;
    }
    ModelType currentModelType() const {
        const auto* m = currentModel();
        return m ? m->type : ModelType::SD15;
    }

    // ── LoRA selection ────────────────────────────────────────────────────────
    std::vector<std::string> availableLoras;
    std::vector<bool>        loraSelected;
    std::vector<float>       loraScales;
    std::vector<std::string> loraScaleInputs;
    bool showLoraPanel      = false;
    int  activeLoraScaleIdx = -1;

    // ── Seed input ────────────────────────────────────────────────────────────
    std::string seedInput;
    int  seedInputCursor = 0;
    bool seedInputActive = false;
    // Ctrl+A in the seed field: the whole seed is selected, so the next edit
    // (type / paste / Backspace / Delete) replaces it. Any cursor move drops it.
    bool seedAllSelected = false;
    // Locked → reuse seedInput every run. Unlocked → a fresh random seed each run,
    // written back into seedInput so the field always shows the seed just used.
    bool seedLocked      = false;

    // ── DSL display (set by controller each update) ───────────────────────────
    Prompt      currentDsl;       // parsed DSL — drives token chip display
    std::string compiledPreview;  // non-empty only for SD1.5 (shows compiled positive)

    // ── Primary action ────────────────────────────────────────────────────────
    // The Generate / Edit Image button lives at the bottom of this rail; the
    // controller checks generateRequested after handleEvent (mirrors ResultPanel).
    bool generateRequested = false;
    // Set by the controller every frame: a generation thread is alive (running,
    // or still winding down after a cancel). The button is drawn disabled and
    // clicks on it are ignored — only one pipeline may run at a time.
    bool generateBusy       = false;
    bool generateCancelling = false;

    // ── Interface ─────────────────────────────────────────────────────────────
    void setRect(const sf::FloatRect& rect);
    void render(sf::RenderWindow& win, sf::Font& font);

    // Returns true if the event was consumed.
    // Also handles mouse-wheel scroll on text areas.
    bool handleEvent(const sf::Event& e);

    // Returns the full path of the selected model dir, or "" if no model is available.
    std::string getSelectedModelDir() const;
    sf::FloatRect getRect() const;

private:
    sf::FloatRect rect_;

    // Hit rects (written during render, read by handleEvent)
    sf::FloatRect btnModelDropdown_;
    sf::FloatRect btnLoraPanel_;
    std::vector<sf::FloatRect> modelDropdownItems_;
    std::vector<sf::FloatRect> loraRowToggleRects_;
    std::vector<sf::FloatRect> loraScaleRects_;
    sf::FloatRect stepsSliderTrack_;
    sf::FloatRect cfgSliderTrack_;
    sf::FloatRect imagesSliderTrack_;
    sf::FloatRect strengthSliderTrack_;
    sf::FloatRect btnHiresToggle_;          // hires-fix enable checkbox
    sf::FloatRect hiresScaleSliderTrack_;
    sf::FloatRect hiresStrengthSliderTrack_;
    sf::FloatRect btnHiresModePixel_;       // upscale-mode segmented toggle (Pixel|Latent)
    sf::FloatRect btnHiresModeLatent_;
    sf::FloatRect btnClearInit_;
    sf::FloatRect btnStrengthSubtle_;
    sf::FloatRect btnStrengthMedium_;
    sf::FloatRect btnStrengthStrong_;
    sf::FloatRect seedField_;
    sf::FloatRect btnSeedLock_;   // lock toggle row (reuse seed vs random each run)
    sf::FloatRect btnGenerate_;   // primary action, pinned to the rail bottom

    // Vertical scroll of the rail body (everything above the pinned Generate
    // button). scrollY_ is the current offset; scrollMax_ and bodyRegion_ are
    // recomputed each render and read by the wheel handler. When content fits,
    // scrollMax_ is 0 and the rail behaves exactly as before.
    float         scrollY_   = 0.f;
    float         scrollMax_ = 0.f;
    sf::FloatRect bodyRegion_;   // scrollable viewport (rail minus pinned button)
    // Scrollbar: the thumb is drawn thin, but the whole right gutter of the body
    // (scrollTrackHit_, outside the cards) grabs it. Both rects are empty when
    // the content fits. scrollGrabDy_ = cursor y minus thumb top while dragging.
    sf::FloatRect scrollThumb_;
    sf::FloatRect scrollTrackHit_;
    bool          draggingScrollbar_ = false;
    float         scrollGrabDy_      = 0.f;
    void          dragScrollbarTo(float mouseY);
    sf::FloatRect loraPanelRect_;    // open LoRA overlay bounds (empty when closed)
    sf::FloatRect modelListRect_;    // open model dropdown list bounds (empty when closed)
    // Overlay lists show at most the rows that fit above the window bottom and
    // scroll by whole rows with the wheel. *_Scroll_ = index of the first row
    // shown; hidden rows keep an empty hit rect so row indices stay stable.
    int           modelListScroll_ = 0;
    int           loraListScroll_  = 0;

    // Slider drag state
    DraggingSlider draggingSlider_ = DraggingSlider::None;

    void drawSlider(sf::RenderWindow& win, sf::Font& font,
                    const sf::FloatRect& track, float normalised,
                    const std::string& label, const std::string& valueStr);

    void drawSingleLineField(sf::RenderWindow& win, sf::Font& font,
                             const sf::FloatRect& field,
                             const std::string& text,
                             int cursor, bool active, bool allSelected = false);

    // Returns true if a click at pos was handled internally.
    bool handleClick(sf::Vector2f pos);
};
