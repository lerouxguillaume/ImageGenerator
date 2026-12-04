#pragma once
#include <filesystem>
#include <atomic>
#include <memory>
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>
#include "../../enum/enums.hpp"
#include "../../gallery/RecordSummary.hpp"

// Right panel: displays the generated image, Generate/Cancel buttons,
// progress bar during generation, and error banner on failure.
class ResultPanel {
public:
    struct GalleryItem {
        std::string                 path;
        std::string                 filename;
        std::shared_ptr<sf::Texture> thumbnail;
        float                       score = -1.f;
        // File time at the last scan: a thumbnail is reused across refreshes only
        // while path and time are unchanged (gallery::carryOverThumbnails).
        std::filesystem::file_time_type modified{};
    };

    // ── Display ───────────────────────────────────────────────────────────────
    sf::Texture resultTexture;
    bool        resultLoaded = false;
    bool        showCheckerboard = false; // render checkerboard behind transparent images
    std::vector<GalleryItem> gallery;
    int                      selectedIndex = -1;
    bool                     showImproveButton = true;
    // False when the selected model has no VAE encoder (img2img impossible):
    // Edit is drawn disabled with a note and its clicks are ignored.
    bool                     editAvailable     = true;

    // ── Generation state (shared with background thread via atomics) ──────────
    bool                         generating          = false;
    std::atomic<bool>            generationDone{false};
    std::atomic<bool>            cancelToken{false};
    std::atomic<int>             generationStep{0};
    std::atomic<int>             generationImageNum{0};
    std::atomic<int>             generationTotalImages{1};
    std::atomic<bool>            generationFailed{false};
    std::atomic<int>             generationId{0};
    std::atomic<GenerationStage> generationStage{GenerationStage::Idle};
    std::string       generationErrorMsg;
    std::string       lastImagePath;
    std::string       displayedImagePath;

    // ── Validation chips (set by controller after selectGalleryImage) ─────────
    struct ValidationChip {
        std::string name;
        int         status = 0; // 0=pass 1=warning 2=fail
        std::string detail;
    };
    std::vector<ValidationChip> validationChips;

    // ── Info column: generation data of the shown image ───────────────────────
    // Rows set by the controller when an image is selected; empty when the file
    // carries no generation data (the column then says so). `showInfo` is the
    // Info button's state: kept while moving through the gallery, not saved.
    std::vector<gallery::InfoRow> infoRows;
    bool                          showInfo = false;
    // What the last Reuse could not restore (a model or LoRA that is gone), shown
    // in the action bar until another image is selected. Set by the controller.
    std::string                   reuseNote;

    // Action flags — set by handleEvent, cleared by controller
    bool improveRequested  = false;
    bool deleteRequested   = false;
    bool reuseRequested    = false;  // put the shown image's settings back in the settings panel
    bool deselectRequested = false;  // unselect the current image → exit edit mode

    // ── Interface ─────────────────────────────────────────────────────────────
    void setRect(const sf::FloatRect& rect);
    void render(sf::RenderWindow& win, sf::Font& font,
                int numSteps); // numSteps needed for progress bar denominator

    // Returns true if the event was consumed.
    bool handleEvent(const sf::Event& e);
    std::string getSelectedImagePath() const;
    sf::FloatRect getRect() const { return rect_; }

private:
    sf::FloatRect rect_;
    sf::FloatRect btnCancelGenerate_;
    sf::FloatRect btnImprove_;
    sf::FloatRect btnDelete_;
    sf::FloatRect btnInfo_;
    sf::FloatRect btnReuse_;
    sf::FloatRect btnDeselect_;                   // × on the preview → unselect
    sf::FloatRect btnGalleryExpand_;              // strip ⇄ grid toggle

    // Single interaction model: click a thumbnail to select; wheel to scroll.
    std::vector<sf::FloatRect> thumbnailRects_;   // on-screen rects of visible thumbs
    std::vector<int> thumbnailIndices_;           // gallery index for each visible thumb
    sf::FloatRect galleryRegion_;                 // scrollable area (for wheel hit-test)
    bool  galleryExpanded_ = false;              // false = bottom strip, true = grid wall
    float galleryScroll_   = 0.f;                 // px; horizontal in strip, vertical in grid
    float galleryScrollMax_ = 0.f;                // clamp bound computed during render
    int   lastSelectedIndex_ = -1;                // to auto-scroll selection into view once

    void renderGallery(sf::RenderWindow& win, sf::Font& font, const sf::FloatRect& area);
    void renderInfo(sf::RenderWindow& win, sf::Font& font, const sf::FloatRect& area);
};
