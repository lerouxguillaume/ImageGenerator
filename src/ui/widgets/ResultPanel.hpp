#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>
#include "../../enum/enums.hpp"
#include "../../gallery/RecordSummary.hpp"
#include "../../inpaint/MaskCanvas.hpp"
#include "../../sheet/SheetLayout.hpp"
#include "../../job/JobStatus.hpp"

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
    // Set by the controller: another image is selected (displayedImagePath,
    // the caption and the Info column are already its own) and its picture is
    // being decoded; resultTexture still holds the one shown before. What
    // needs the picture itself (Edit, Detail, Upscale, the mask) waits.
    bool        resultPending = false;
    bool        showCheckerboard = false; // render checkerboard behind transparent images
    std::vector<GalleryItem> gallery;
    int                      selectedIndex = -1;
    bool                     showImproveButton = true;
    // False when the selected model has no VAE encoder (img2img impossible):
    // Edit is drawn disabled with a note and its clicks are ignored.
    bool                     editAvailable     = true;

    // ── The job (its progress and outcome are the controller's JobStatus) ─────
    // Set by the controller before the first frame; read here, never written
    // but for the preview frame taken.
    JobStatus*        job        = nullptr;
    bool              generating = false;
    // The Cancel button was clicked: the controller stops the worker. Window
    // thread only.
    bool              cancelRequested = false;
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
    // The file name of the image Delete just moved to the trash: said in the
    // action bar with an Undo button, until another image is selected or a
    // job starts. Set by the controller.
    std::string                   deletedNote;

    // ── Upscale: the shown image enlarged into a new file ─────────────────────
    // Set by the controller: whether an upscaler is installed, its name (for the
    // note shown when there is none) and its own scale. `upscaleScale` is the
    // button's choice, cycled by the small button next to Upscale; not saved.
    bool        upscaleAvailable = false;
    int         upscaleMaxScale  = 4;
    int         upscaleScale     = 4;
    // Which upscaler: the small "v" button after the scale opens the list of
    // the installed ones, each with its name and what it is good at (its
    // description file). Set by the controller: the list and the one in use.
    // A click on a row sets `upscalerPicked` (the controller reads and clears
    // it, and saves the choice); the hires mode "Upscaler" uses the same one.
    struct UpscalerChoice { std::string name, description; };
    std::vector<UpscalerChoice> upscalerChoices;
    int  upscalerChosen   = -1;
    bool showUpscalerList = false;
    int  upscalerPicked   = -1;
    // A click anywhere but on the list and its button closes the list; the
    // controller calls it for every click, the rail's included.
    void closeUpscalerListUnless(sf::Vector2f clickAt) {
        if (showUpscalerList && !upscalerListRect_.contains(clickAt) && !btnUpscalerList_.contains(clickAt))
            showUpscalerList = false;
    }

    // ── Detail: the faces of the shown image redrawn into a new file ──────────.
    //Set by the controller when an image is
    // selected: whether it can be detailed, and when not, why (shown as a note).
    // `detailing` is on while the job runs: the progress box then counts faces.
    bool        detailAvailable = false;
    std::string detailNote;
    bool        detailing       = false;

    // ── Inpainting mask ──────────────────────
    // The mask of the Edit source: the Edit session's (edit::Session, in the
    // settings panel), given by the view. The controller sets the three values
    // below each frame. The panel paints into the canvas and shows it.
    inpaint::MaskCanvas* maskCanvas = nullptr;
    bool  maskShown = false;   // the shown image is the Edit source: draw its mask
    bool  maskMode  = false;   // and the brush is on: left drag paints, right drag erases
    float maskBrush = 0.04f;   // brush radius, as a part of the image's shorter side

    // ── Contact sheet ─────────────────────
    // The images marked with Ctrl+click, in the order they were marked. The
    // Sheet button of the gallery header asks for one image with all of them
    // side by side. The controller drops the marks of files that are gone and
    // all of them once the sheet is made.
    std::vector<std::string> markedPaths;
    bool        sheetRequested = false;
    bool        composingSheet = false;   // on while the job runs: the progress box says so

    // Action flags — set by handleEvent, cleared by controller
    bool improveRequested  = false;
    bool deleteRequested   = false;
    bool undoDeleteRequested = false;  // the Undo of deletedNote
    bool reuseRequested    = false;  // put the shown image's settings back in the settings panel
    bool upscaleRequested  = false;  // enlarge the shown image `upscaleScale` times
    bool detailRequested   = false;  // redraw the faces of the shown image
    bool deselectRequested = false;  // unselect the current image → exit edit mode

    // ── Interface ─────────────────────────────────────────────────────────────
    void setRect(const sf::FloatRect& rect);
    void render(sf::RenderWindow& win, sf::Font& font,
                int numSteps); // numSteps needed for progress bar denominator

    // Returns true if the event was consumed.
    bool handleEvent(const sf::Event& e);
    // A key that moves the selection in the gallery (the arrows, Home, End).
    // The controller keeps these from the panel while a text field has the
    // focus or a list is open.
    static bool isGalleryKey(sf::Keyboard::Key key);
    std::string getSelectedImagePath() const;
    sf::FloatRect getRect() const { return rect_; }

private:
    sf::FloatRect rect_;
    sf::FloatRect btnCancelGenerate_;
    sf::FloatRect btnImprove_;
    sf::FloatRect btnDelete_;
    sf::FloatRect btnUndoDelete_;
    sf::FloatRect btnInfo_;
    sf::FloatRect btnReuse_;
    sf::FloatRect btnDetail_;
    sf::FloatRect btnUpscale_;
    sf::FloatRect btnUpscaleScale_;               // x2 / x4 choice
    sf::FloatRect btnUpscalerList_;               // opens the list of the upscalers
    sf::FloatRect upscalerListRect_;              // the open list's bounds (empty when closed)
    std::vector<sf::FloatRect> upscalerRowRects_; // by upscaler
    sf::FloatRect btnDeselect_;                   // × on the preview → unselect
    sf::FloatRect btnInfoClose_;                  // × in the Info column's header → close it
    sf::FloatRect btnGalleryExpand_;              // strip ⇄ grid toggle
    sf::FloatRect btnSheet_;                      // contact sheet of the marked images

    // Mask painting: where the image is on screen (the part not covered by the
    // Info column), the overlay built from the canvas, the stroke in progress.
    sf::FloatRect imageRect_;
    sf::FloatRect imagePaintRect_;
    sf::Texture   maskTexture_;
    sf::Texture   previewTexture_;          // the last frame of job->preview
    bool          previewShown_ = false;
    unsigned      previewSeen_  = 0;
    unsigned      maskTextureRevision_ = 0;
    bool          maskTextureValid_    = false;
    bool          painting_ = false;
    bool          paintErases_ = false;
    sf::Vector2f  paintLast_;
    sf::Vector2f  cursor_;
    // Screen position → canvas pixels, and the brush radius in canvas pixels.
    sf::Vector2f toCanvas(sf::Vector2f screen) const;
    float        brushRadiusOnCanvas() const;
    int          paintEndX() const;

    // Single interaction model: click a thumbnail to select; wheel to scroll.
    std::vector<sf::FloatRect> thumbnailRects_;   // on-screen rects of visible thumbs
    std::vector<int> thumbnailIndices_;           // gallery index for each visible thumb
    sf::FloatRect galleryRegion_;                 // scrollable area (for wheel hit-test)
    bool  galleryExpanded_ = false;              // false = bottom strip, true = grid wall
    float galleryScroll_   = 0.f;                 // px; horizontal in strip, vertical in grid
    float galleryScrollMax_ = 0.f;                // clamp bound computed during render
    int   lastSelectedIndex_ = -1;                // to auto-scroll selection into view once
    int   galleryCols_ = 0;                       // images in a row of the grid; 0 in the strip
    // Info column: where it is (empty when not drawn), and its scroll in px.
    sf::FloatRect infoRect_;
    float infoScroll_    = 0.f;
    float infoScrollMax_ = 0.f;
    std::string infoScrollFor_;                   // the image the scroll belongs to

    void renderGallery(sf::RenderWindow& win, sf::Font& font, const sf::FloatRect& area);
    void renderInfo(sf::RenderWindow& win, sf::Font& font, const sf::FloatRect& area);
};
