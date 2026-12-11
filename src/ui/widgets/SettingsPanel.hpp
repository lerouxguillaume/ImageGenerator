#pragma once
#include <array>
#include <atomic>
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>
#include "../../sd/core/GenerationParams.hpp"  // GenerationParams, LoraEntry
#include "../../prompt/Prompt.hpp"
#include "../../edit/EditSession.hpp"
#include "../../prompt/PromptBlocks.hpp"
#include "../../region/RegionPlan.hpp"
#include "../../enum/enums.hpp"
#include "../../import/ImportedModelRegistry.hpp"   // ModelCapabilities
#include "../../lora/LoraCatalog.hpp"               // Words
#include "../../models/ModelSelection.hpp"
#include "../../size/ImageSize.hpp"
#include "../../size/RunPlan.hpp"
#include "MultiLineTextArea.hpp"
#include "SingleLineTextField.hpp"
#include "../SliderTypes.hpp"

// Left panel: model selector, LoRA panel, prompts, sliders, seed input.
// Owns its own rendering and all input handling for this region.
class SettingsPanel {
public:
    // ── Prompt fields ─────────────────────────────────────────────────────────
    MultiLineTextArea positiveArea{2000};
    MultiLineTextArea negativeArea{2000, 3};

    // ── Prompt in blocks ───────────────────────
    // The PROMPT card has two forms, chosen by a switch in its header: Classic
    // (positiveArea) and Blocks (one field per block, joined in order when the
    // prompt is compiled). The negative field is the same in both. Read and
    // write the prompt through the functions below, not through the fields:
    // only the fields of the current form are shown and take input. The rules
    // of the form are prompt_blocks::Form; the panel keeps the fields and the focus.
    bool blocksMode() const { return promptForm_.blocks(); }
    // The form kept in the settings, at start.
    void restorePromptForm(bool blocks) { promptForm_.restore(blocks); }
    std::array<MultiLineTextArea, prompt_blocks::kCount> blockAreas;

    // The positive prompt as one text, in either form.
    std::string positiveText() const;
    // The prompt of the fields; in Blocks it carries the cut into blocks.
    Prompt      promptDsl() const;
    // Loads a prompt (preset, Reuse). The form follows the prompt: Blocks when
    // it carries a cut, Classic otherwise.
    void setPrompt(const Prompt& p);
    // Loads two texts as a classic prompt; the form becomes Classic.
    void setClassicPrompt(const std::string& positive, const std::string& negative);
    // Loads a positive text without changing the form: in Blocks it goes to the
    // first block. For the model's default prompt.
    void setPositiveKeepingForm(const std::string& positive);
    // Classic → Blocks: the blocks come back as they were when the text has not
    // changed since Blocks was left; otherwise the whole text goes to the first
    // block. Blocks → Classic: the blocks joined.
    void setBlocksMode(bool on);
    bool promptFieldActive() const;
    void clearPromptFocus();
    // Tokens of the compiled positive prompt, boosters included (set by the
    // controller; -1 = not known). CLIP reads kPromptTokenLimit of them at
    // once: a longer prompt is cut into `promptChunks` chunks, and
    // `promptDropped` tokens fall past the last chunk allowed.
    int  promptTokens  = -1;
    int  promptChunks  = 1;
    int  promptDropped = 0;
    static constexpr int kPromptTokenLimit = 75;

    // ── A prompt per region ─────────────
    // The REGIONS card, under the PROMPT card: a switch, a layout that cuts the
    // image into two or three equal parts, and one text field per part. The
    // prompt above stays the main one, in either of its forms. A field of a
    // part the layout does not have keeps its text and is not shown.
    bool           regionsOn    = false;
    region::Layout regionLayout = region::Layout::Columns2;
    std::array<MultiLineTextArea, region::kMaxParts> regionAreas;
    // The layout and the texts as typed.
    region::Card regionCard() const;
    // Puts a layout and its texts on the card and turns it on (preset, Reuse).
    void setRegionCard(const region::Card& card);
    // Off: the fields lose the focus and keep their texts.
    void setRegionsOn(bool on);
    void setRegionLayout(region::Layout layout);
    // True when a run started now would have regions: on, with a text.
    bool regionsActive() const { return regionsOn && !region::fromCard(regionCard()).empty(); }
    // Tokens of the longest region text with the prompt after it, as the text
    // encoder gets it (set by the controller, like promptTokens; -1 = not known
    // or no region text).
    int  regionTokens  = -1;
    int  regionChunks  = 1;
    int  regionDropped = 0;

    // ── Generation parameters ─────────────────────────────────────────────────
    GenerationParams generationParams;

    // ── Model selection ───────────────────────────────────────────────────────
    // The model list and the selected model (models::Selection: its rules).
    // Changed by the controller only, through its calls, each of which says
    // whether the model's defaults apply; the panel reads it and asks.
    models::Selection modelSelection;
    // A model clicked in the list (its index), for the controller to select by
    // hand; -1 when none.
    int  modelPicked = -1;
    bool showModelDropdown = false;
    std::string activePresetId; // empty when no preset is active

    // Returns the selected entry, or nullptr when no model is available.
    const models::Entry* currentModel() const { return modelSelection.current(); }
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
    // Whether an upscaler model is installed (set by the controller). The
    // Upscaler hires mode needs it, and the Pixel capability of the model.
    bool upscalerAvailable = false;
    // The name of the upscaler in use (the one chosen beside the Upscale
    // button), for the line under the hires modes. Set by the controller.
    std::string upscalerName;
    // The card's whole memory in MiB, 0 when no card is detected (set by the
    // controller). The line under the hires scale slider warns from it.
    long long gpuTotalMb = 0;
    // The hires pass as a run started now would have it (imagesize::hiresRun,
    // the rules the job builder and the pipeline use): its mode (Pixel and
    // Upscaler fall back to Latent without a dynamic VAE encoder, Upscaler to
    // Pixel without an upscaler), its scale and size, the slider's end.
    imagesize::HiresRun hiresNow() const;
    UpscaleMode effectiveHiresMode() const { return hiresNow().mode; }
    // The selected model's capabilities as the size and hires rules take them;
    // no model: none.
    imagesize::Capable currentCapable() const {
        return {currentModelHiresCapable(), currentModelPixelHiresCapable(), currentModelVaeEncoderAvailable()};
    }
    bool currentModelPixelHiresCapable() const {
        const auto* m = currentModel();
        return m && m->capabilities.pixelHiresCapable;
    }
    ModelType currentModelType() const {
        const auto* m = currentModel();
        return m ? m->type : ModelType::SD15;
    }

    // ── Image size ───────────────────────────
    // The SIZE card: five sizes by their ratio, and two fields for any other.
    // generationParams.width / height hold the choice (0 = the model's own);
    // the fields show it and are read back when they lose the focus.
    SingleLineTextField sizeWField{4, text_input::signedInteger};
    SingleLineTextField sizeHField{4, text_input::signedInteger};
    int  sizeFieldActive = 0;   // 0 = none, 1 = width, 2 = height
    bool sizeInputActive() const { return sizeFieldActive != 0; }
    // Takes what the fields hold as the size (as the family can run it) and
    // gives up their focus. A field that holds no number keeps its old value.
    void commitSizeFields();
    // The size the two fields would give if they were taken now (what Enter
    // does): an empty or unreadable field keeps the size in effect, and the
    // result is one the model can run.
    imagesize::Size typedSize() const;
    // Gives up the focus and forgets what was typed.
    void cancelSizeFields() { sizeFieldActive = 0; }
    // The Edit: its source and what belongs to it (the mask, the brush, the
    // sides to extend). Every change of the source goes through it; the result
    // panel paints into its mask.
    edit::Session editSession;
    // The run's parameters as a job takes them: the panel's, with the Edit's
    // source and extension.
    GenerationParams runParams() const {
        GenerationParams p = generationParams;
        p.initImagePath = editSession.source();
        p.extend        = editSession.extend();
        return p;
    }
    // The size a run started now would have (imagesize::runSize, the rule of
    // the pipeline): the choice above, the source's in Edit, and the model's
    // own on a model exported at a fixed size.
    imagesize::Size runSize() const;
    // Whether the selected model takes another size than its own.
    bool sizeChoiceAvailable() const { return currentModelHiresCapable(); }
    // The end of the hires scale slider: lower on SDXL when the base is large.
    float hiresScaleMax() const;

    // ── LoRA selection ────────────────────────────────────────────────────────
    std::vector<std::string> availableLoras;
    std::vector<bool>        loraSelected;
    // The family each file is for, read from its header by the controller:
    // 0 = not known, 1 = SD 1.5, 2 = SDXL. The list shows the LoRAs of the
    // selected model's family and those whose family is not known.
    enum : unsigned char { kLoraFamilyUnknown = 0, kLoraFamilySd15 = 1, kLoraFamilySdxl = 2 };
    std::vector<unsigned char> loraFamilies;
    bool loraShown(size_t i) const {
        if (i >= loraFamilies.size() || loraFamilies[i] == kLoraFamilyUnknown || !currentModel()) return true;
        return (loraFamilies[i] == kLoraFamilySdxl) == (currentModelType() == ModelType::SDXL);
    }
    // A tick on a LoRA the list does not show (the other family's) is kept:
    // it comes back with a model of its family, for the session. It does not
    // count meanwhile: the run takes the shown ones (jobbuilder::tickedLoras)
    // and the button counts them.
    std::vector<bool> lorasShown() const {
        std::vector<bool> shown(availableLoras.size());
        for (size_t i = 0; i < shown.size(); ++i) shown[i] = loraShown(i);
        return shown;
    }
    int tickedLoraCount() const {
        int n = 0;
        for (size_t i = 0; i < loraSelected.size(); ++i)
            if (loraSelected[i] && loraShown(i)) ++n;
        return n;
    }
    // loraScales[i] is the value of loraScaleFields[i], kept in step on every
    // edit (an empty or lone "." field counts as 0). Build the fields with
    // newLoraScaleField().
    std::vector<float>               loraScales;
    std::vector<SingleLineTextField> loraScaleFields;
    static SingleLineTextField newLoraScaleField();
    bool showLoraPanel      = false;
    int  activeLoraScaleIdx = -1;
    // The words each file is called with, read from its header by the
    // controller (lora_catalog::wordsOf), by the same index. A row whose file
    // has some carries a "words" mark: a click on it opens them beside the
    // list, and a click on a word copies it. loraWordsOpen is the index of the
    // LoRA whose words are open, -1 when none; they close with the list.
    std::vector<lora_catalog::Words> loraWords;
    int loraWordsOpen = -1;

    // ── Seed input ────────────────────────────────────────────────────────────
    // Digits with an optional leading '-', 20 characters at most; read with
    // .text(), loaded with .setText().
    SingleLineTextField seedField{20, text_input::signedInteger};
    bool seedInputActive = false;
    // Locked → reuse the seed field every run. Unlocked → a fresh random seed each
    // run, written back into the field so it always shows the seed just used.
    bool seedLocked      = false;

    // ── DSL display (set by controller each update) ───────────────────────────
    Prompt      currentDsl;       // parsed DSL — drives token chip display
    std::string compiledPreview;  // the positive prompt as the text encoder gets it, shown under the field

    // ── Inpainting mask ──────────────────────
    // The Edit card's mask tools. The mask and the brush switch are editSession's.
    float maskBrush          = 0.04f;   // brush radius, part of the image's shorter side
    static constexpr float kMaskBrushMin = 0.01f;
    static constexpr float kMaskBrushMax = 0.15f;
    bool  maskSourceShown    = false;   // set by the controller: the source is the shown image
    // ── Outpainting ───
    // The sides chosen are editSession.extend() (0 = not that side), each at
    // extendAmount pixels.
    int   extendAmount       = 256;
    static constexpr int kExtendMin = 64;
    static constexpr int kExtendMax = 512;
    // The model can run an image of another size than its own, source included.
    bool  extendAvailable() const { return imagesize::canExtend(currentCapable()); }
    // An Edit run started now would extend its source.
    bool  extendOn() const {
        return editSession.active() && editSession.extend().any()
            && currentModelVaeEncoderAvailable() && extendAvailable();
    }
    // The colour of the fill "A colour", typed as six hex digits. The field
    // shows generationParams.maskFillColour and is read back when it loses the
    // focus; anything but six digits keeps the colour as it was.
    SingleLineTextField fillColourField{6, text_input::hexDigits};
    int  colourFieldActive = 0;   // 0 = none, 1 = the fill's colour, 2 = the recolour's
    // Recolour: the painted area of the source
    // given this colour, in a new image, without a generation. The field works
    // as the fill's does.
    std::uint32_t       recolourColour = 0x808080;
    SingleLineTextField recolourField{6, text_input::hexDigits};
    bool                recolourRequested = false;   // Recolour was clicked
    bool colourInputActive() const { return colourFieldActive != 0; }
    void commitColourFields();
    void cancelColourFields() { colourFieldActive = 0; }

    // ── ControlNet ───────────────────────────
    // The CONTROLNET card: the image follows a control image. The controller
    // sets the list (the ControlNets installed for the selected model's family)
    // and the preview; a run takes its settings from controlConfig().
    struct ControlNetChoice {
        std::string id;     // folder name
        std::string name;   // shown
        std::string dir;
        controlnet::Reads reads = controlnet::Reads::Unknown;   // what it was trained on
    };
    std::vector<ControlNetChoice> controlNets;
    int         controlNetIdx      = 0;
    bool        controlOn          = false;
    std::string controlImagePath;            // the image given; empty = none yet
    // How the image is read: a photo whose edges are used, or a control image.
    controlnet::ImageMethod controlMethod = controlnet::ImageMethod::Canny;
    // Edge detail, 0 to 1: more lines at 1. Mapped to the two thresholds of
    // the edge detection by controlnet::cannyFromDetail().
    float       controlEdgeDetail  = 0.4f;
    float       controlStrength    = 1.0f;   // 0 to 2
    // The pose detectors installed (set by the controller) and the one the
    // card uses, by id; empty or not in the list = the first. The `Detector`
    // row is shown only with several installed.
    struct DetectorChoice {
        std::string id;
        std::string name;
    };
    std::vector<DetectorChoice> poseDetectors;
    std::vector<DetectorChoice> depthDetectors;   // the same for depth
    std::string controlDetector;
    // The detectors the card's method chooses among; none for a method that
    // runs no detector.
    const std::vector<DetectorChoice>& controlDetectorChoices() const {
        static const std::vector<DetectorChoice> none;
        return controlMethod == controlnet::ImageMethod::Pose    ? poseDetectors
               : controlMethod == controlnet::ImageMethod::Depth ? depthDetectors : none;
    }
    // Set by the controller: what the card says where the preview would be
    // ("Detecting pose...", "No pose found in this image"). Empty = nothing.
    std::string controlPreviewNote;
    // What the selected ControlNet reads; Unknown when none is listed.
    controlnet::Reads controlReads() const {
        return static_cast<size_t>(controlNetIdx) < controlNets.size()
            ? controlNets[static_cast<size_t>(controlNetIdx)].reads : controlnet::Reads::Unknown;
    }
    // A photo is read the way the selected ControlNet was trained on: called
    // whenever the selection changes (a click on `Type`, the list filled again
    // for another model, a preset, Reuse). The detector chosen was one of the
    // method left, so it goes with it.
    void matchControlMethodToNet();
    static constexpr float kControlStrengthMax = controlnet::kStrengthMax;
    // The card as config.json and a preset keep it. An empty id when no
    // ControlNet is listed.
    controlnet::CardSettings controlCardSettings() const;
    // Puts the image, the method, the edge detail and the strength on the card
    // (clamped). The ControlNet itself is the controller's to select, by id.
    void setControlCardSettings(const controlnet::CardSettings& card);
    // Set by the controller: an image is selected in the gallery ("Use selected").
    bool controlSelectedAvailable   = false;
    // Action flags, read and cleared by the controller.
    bool controlChooseRequested      = false;   // "Choose image": open the file dialog
    bool controlUseSelectedRequested = false;   // "Use selected": take the gallery's image
    // The control image as the model will read it (RGBA, w x h), drawn in the
    // card. The controller makes it again when the image or the edge settings change.
    void setControlPreview(const sf::Uint8* rgba, unsigned w, unsigned h);
    void clearControlPreview();
    // A preview has been asked for and is not there yet: the card keeps the
    // preview's place, empty, until setControlPreview or clearControlPreview.
    // A card shorter for those frames pulled a rail scrolled to its bottom up
    // by the preview's height, and it stayed there (QA pass 22).
    void awaitControlPreview();
    // True when a run started now would use the ControlNet.
    bool controlActive() const {
        return controlOn && !controlImagePath.empty()
            && static_cast<size_t>(controlNetIdx) < controlNets.size();
    }
    // The settings of that run; a config that is off when controlActive() is false.
    ControlConfig controlConfig() const;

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
    // The open words of a LoRA. Drawn by the view after the result panel: they
    // stand beside the LoRA list, over what is right of the rail.
    void renderLoraWords(sf::RenderWindow& win, sf::Font& font);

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
    sf::FloatRect btnPromptClassic_;        // PROMPT card header: Classic | Blocks
    sf::FloatRect btnPromptBlocks_;
    sf::FloatRect btnRegionsToggle_;        // REGIONS card: the switch row
    std::array<sf::FloatRect, region::kLayouts.size()> btnRegionLayout_{};
    prompt_blocks::Form promptForm_;
    // The texts of the prompt fields, and those texts written back (only the
    // fields whose text changes: the others keep their caret).
    prompt_blocks::Fields promptFields() const;
    void writePromptFields(const prompt_blocks::Fields& f);
    // The prompt fields of the current form, in Tab order.
    std::vector<MultiLineTextArea*> promptAreas();
    sf::FloatRect btnLoraPanel_;
    std::vector<sf::FloatRect> modelDropdownItems_;
    std::vector<sf::FloatRect> loraRowToggleRects_;
    std::vector<sf::FloatRect> loraScaleRects_;
    std::vector<sf::FloatRect> loraWordsMarkRects_;   // by LoRA; empty where there is no mark
    sf::Vector2f               loraWordsAnchor_;      // where the open words go: right of the list, at their row
    sf::FloatRect              loraWordsRect_;        // the open words' bounds (empty when closed)
    std::vector<sf::FloatRect> loraWordChipRects_;    // by word of the open LoRA
    std::string                loraWordCopied_;       // the word last copied there, for its line
    std::array<sf::FloatRect, 4> btnSampler_{};    // SAMPLING card: DPM++ 2M | Euler | Euler a | LCM
    std::array<sf::FloatRect, 3> btnSchedule_{};   // Karras | Normal | SGM uniform
    sf::FloatRect stepsSliderTrack_;
    sf::FloatRect cfgSliderTrack_;
    sf::FloatRect imagesSliderTrack_;
    sf::FloatRect strengthSliderTrack_;
    std::array<sf::FloatRect, imagesize::kNamedCount> btnSize_{};   // SIZE card: the named sizes
    sf::FloatRect sizeWRect_;
    sf::FloatRect sizeHRect_;
    sf::FloatRect btnHiresToggle_;          // hires-fix enable checkbox
    sf::FloatRect hiresScaleSliderTrack_;
    sf::FloatRect hiresStrengthSliderTrack_;
    sf::FloatRect btnHiresModePixel_;       // upscale-mode segmented toggle (Pixel|Latent)
    sf::FloatRect btnHiresModeLatent_;
    sf::FloatRect btnHiresModeUpscaler_;    // third choice: an upscaler model in place of the resize
    sf::FloatRect btnClearInit_;
    sf::FloatRect btnMaskTool_;
    sf::FloatRect btnMaskClear_;
    sf::FloatRect btnMaskFillOriginal_;     // what the painted area starts from
    sf::FloatRect btnMaskFillSurroundings_;
    sf::FloatRect btnMaskFillColour_;
    sf::FloatRect btnMaskFillNoise_;
    sf::FloatRect fillColourRect_;          // the hex field of the fill's colour
    sf::FloatRect recolourRect_;            // the hex field of the recolour
    sf::FloatRect btnRecolour_;
    sf::FloatRect maskBrushSliderTrack_;
    sf::FloatRect maskFeatherSliderTrack_;  // the soft edge around the painted area
    std::array<sf::FloatRect, 4> btnExtend_{};   // left, top, right, bottom
    sf::FloatRect extendSliderTrack_;       // pixels added on each chosen side
    sf::FloatRect btnStrengthSubtle_;
    sf::FloatRect btnStrengthMedium_;
    sf::FloatRect btnStrengthStrong_;
    sf::FloatRect btnControlToggle_;        // CONTROLNET card
    sf::FloatRect btnControlModel_;         // the ControlNet's name; a click takes the next one
    sf::FloatRect btnControlChoose_;
    sf::FloatRect btnControlUseSelected_;
    sf::FloatRect btnControlClear_;
    sf::FloatRect btnControlEdges_;
    sf::FloatRect btnControlDetector_;
    sf::FloatRect controlDetailSliderTrack_;
    sf::FloatRect controlStrengthSliderTrack_;
    sf::Texture   controlPreviewTex_;
    bool          controlPreviewSet_ = false;
    bool          controlPreviewPending_ = false;
    sf::FloatRect seedField_;
    sf::FloatRect btnContactSheet_;   // toggle row under Images: a batch also writes its contact sheet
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
    void applyDraggedSlider(float mouseX);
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

    // Returns true if a click at pos was handled internally.
    bool handleClick(sf::Vector2f pos);
};
