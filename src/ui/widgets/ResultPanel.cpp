#include "ResultPanel.hpp"
#include "../../gallery/OutputGallery.hpp"
#include "../Buttons.hpp"
#include "../Helpers.hpp"
#include "../Theme.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

using Helpers::drawRect;
using Helpers::drawText;
using Helpers::drawTextC;
using Helpers::drawTextR;
using Helpers::fitText;
using Helpers::wrapLines;

namespace {

// Width of a line of plain text at that size.
static float measureText(const sf::Font& font, const std::string& text, unsigned size) {
    return sf::Text(text, font, size).getLocalBounds().width;
}

static std::string stageLabelText(GenerationStage stage, int step, int numSteps) {
    switch (stage) {
    case GenerationStage::DetectingPose:   return "Detecting pose...";
    case GenerationStage::EstimatingDepth: return "Estimating depth...";
    case GenerationStage::DetectingFaces:  return "Looking for faces...";
    case GenerationStage::LoadingModel:    return "Loading model...";
    case GenerationStage::EncodingText:    return "Encoding prompt...";
    case GenerationStage::EncodingImage:   return "Encoding image...";
    case GenerationStage::Denoising:       return "Step " + std::to_string(step) + " / " + std::to_string(numSteps);
    case GenerationStage::HiresUpscaling:  return "Hi-res upscale...";
    case GenerationStage::HiresDenoising:
        // The label flips the instant pass 2 begins — i.e. it is already showing
        // during the one-time per-shape ORT/CUDA setup stall on the first hires
        // Run (no extra warmup session; the status is the mitigation).
        return "Hi-res refine — step " + std::to_string(step) + " / " + std::to_string(numSteps);
    case GenerationStage::DecodingImage:   return "Decoding image...";
    case GenerationStage::ComposingSheet:  return "Reading the images...";
    case GenerationStage::Recolouring:     return "Changing the colour...";
    case GenerationStage::Upscaling:
        return numSteps > 0 ? "Tile " + std::to_string(step) + " / " + std::to_string(numSteps)
                            : "Loading upscaler...";
    default:
        return numSteps > 0
            ? "Step " + std::to_string(step) + " / " + std::to_string(numSteps)
            : "Generating...";
    }
}

constexpr float kThumb    = 84.f;   // thumbnail edge
constexpr float kThumbGap = 8.f;
constexpr float kHeaderH  = 30.f;   // gallery header row
constexpr float kStripH   = 150.f;  // gallery strip height (header + one row)
constexpr float kInfoW    = 280.f;  // Info column
constexpr float kInfoMinImageW = 280.f;  // narrower than this, the column goes over the image
constexpr std::size_t kInfoMaxLines = 400;  // a prompt in the Info column: whole, in practice

}

void ResultPanel::setRect(const sf::FloatRect& rect) {
    rect_ = rect;
}

void ResultPanel::render(sf::RenderWindow& win, sf::Font& font, int numSteps) {
    // No job status yet (before the controller's first update): as an idle one.
    static JobStatus idle;
    JobStatus& status = job ? *job : idle;
    const GenerationStage stage = status.stage.load();
    // An upscale counts tiles, not the denoising steps of the settings.
    const bool upscaling = stage == GenerationStage::Upscaling;
    // So does a detail: the steps of one redraw, known once the faces are found.
    if (upscaling || detailing) numSteps = status.stepTotal.load();
    const auto& theme = Theme::instance();
    const auto& colors = theme.colors();
    const auto& metrics = theme.metrics();
    const auto& type = theme.typography();
    const float x  = rect_.left;
    const float y  = rect_.top;
    const float w  = rect_.width;
    const float h  = rect_.height;
    const float cx = x + w / 2.f;
    const float actionBarX = x + 16.f;
    const float actionBarW = w - 32.f;
    const float actionButtonH = 30.f;
    // The buttons of the action bar sit on one row when the panel is wide
    // enough. In a narrow panel they get smaller and go onto more rows, and the
    // bar grows upwards. Upscale and its small scale button stay together.
    constexpr float actionScaleW = 38.f;
    constexpr float actionRowGap = 6.f;
    const float actionInnerW = actionBarW - 16.f;
    const int   actionButtons = showImproveButton ? 6 : 5;
    constexpr float actionChoiceW = 24.f;
    // What the scale button and the button of the upscalers' list add to Upscale.
    const float actionLastW = 4.f + actionScaleW + 4.f + actionChoiceW;
    float actionAuxW = 76.f;
    float actionGap  = 10.f;
    int   actionRows = 1;
    if (resultLoaded
        && static_cast<float>(actionButtons) * actionAuxW
               + static_cast<float>(actionButtons - 1) * actionGap + actionLastW > actionInnerW) {
        actionAuxW = 58.f;
        actionGap  = 6.f;
        float used = 0.f;   // same rule as placeAction below
        for (int i = 0; i < actionButtons; ++i) {
            const float bw = actionAuxW + (i == actionButtons - 1 ? actionLastW : 0.f);
            if (used > 0.f && used + bw > actionInnerW) { ++actionRows; used = 0.f; }
            used += bw + actionGap;
        }
    }
    const float actionBarH = 44.f + static_cast<float>(actionRows - 1) * (actionButtonH + actionRowGap);
    const float actionBarY = y + h - 16.f - actionBarH;

    // Panel background
    drawRect(win, rect_, colors.panel2, colors.border, metrics.borderWidth);
    drawRect(win, {x + 1.f, y + 1.f, w - 2.f, h - 2.f}, colors.surfaceInset, sf::Color::Transparent, 0.f);

    if (generating) {
        btnGalleryExpand_ = {};
        btnSheet_ = {};
        thumbnailRects_.clear();
        thumbnailIndices_.clear();
        // ── Generating overlay ────────────────────────────────────────────────
        sf::RectangleShape overlay({w, h});
        overlay.setPosition(x, y);
        overlay.setFillColor(colors.overlay);
        win.draw(overlay);

        constexpr float modalW = 340.f;
        constexpr float modalH = 148.f;

        // Live preview: the last frame of the run, enlarged and smoothed. With
        // one, the progress box goes to the bottom so that it does not cover it.
        if (preview::Frame frame; status.preview.take(frame, previewSeen_)) {
            previewShown_ = false;
            if (!frame.empty()) {
                sf::Image img;
                img.create(static_cast<unsigned>(frame.w), static_cast<unsigned>(frame.h), frame.rgba.data());
                previewShown_ = previewTexture_.loadFromImage(img);
                previewTexture_.setSmooth(true);
            }
        }
        if (previewShown_) {
            const sf::Vector2u size = previewTexture_.getSize();
            const float areaX = x + 16.f, areaY = y + 16.f;
            const float areaW = w - 32.f;
            const float areaH = h - 32.f - modalH - 16.f;
            if (size.x > 0 && size.y > 0 && areaW > 40.f && areaH > 40.f) {
                const float scale = std::min(areaW / static_cast<float>(size.x), areaH / static_cast<float>(size.y));
                sf::Sprite sprite(previewTexture_);
                sprite.setScale(scale, scale);
                sprite.setPosition(std::round(areaX + (areaW - static_cast<float>(size.x) * scale) / 2.f),
                                   std::round(areaY + (areaH - static_cast<float>(size.y) * scale) / 2.f));
                win.draw(sprite);
            }
        }

        const float modalX = cx - modalW / 2.f;
        const float modalY = previewShown_ ? y + h - 16.f - modalH : y + h / 2.f - modalH / 2.f;
        const sf::FloatRect modalBox{modalX, modalY, modalW, modalH};
        drawRect(win, modalBox, colors.panel, colors.borderHi, metrics.borderWidth);

        const int imgNum   = status.image.load();
        const int imgTotal = status.imageTotal.load();
        const std::string imgLabel = upscaling ? "Upscaling image..."
            : composingSheet ? "Making the contact sheet..."
            : stage == GenerationStage::Recolouring ? "Recolouring the painted area..."
            : detailing
            ? (imgNum > 0 && imgTotal > 0
                   ? "Redrawing face " + std::to_string(imgNum) + " / " + std::to_string(imgTotal) + "..."
                   : "Detailing image...")
            : imgTotal > 1
            ? "Generating image " + std::to_string(imgNum) + " / " + std::to_string(imgTotal) + "..."
            : "Generating image...";
        drawTextC(win, font, imgLabel, colors.goldLt, cx, modalY + 16.f, 15, true);

        const int   currentStep = status.step.load();
        const float progress    = numSteps > 0
            ? std::clamp(static_cast<float>(currentStep) / static_cast<float>(numSteps), 0.f, 1.f) : 0.f;
        constexpr float barPad = 20.f;
        constexpr float barH   = 10.f;
        const float barW = modalW - barPad * 2.f;
        const float barX = modalX + barPad;
        const float barY = modalY + 48.f;
        drawRect(win, {barX, barY, barW, barH}, colors.surfaceInset, colors.border, metrics.borderWidth);
        if (progress > 0.f)
            drawRect(win, {barX, barY, barW * progress, barH}, colors.gold);

        const std::string stepLabel = stageLabelText(status.stage.load(), currentStep, numSteps);
        drawTextC(win, font, stepLabel, colors.muted, cx, modalY + 72.f, type.compact);

        btnCancelGenerate_ = {cx - 55.f, modalY + modalH - 34.f, 110.f, 26.f};
        drawButton(win, btnCancelGenerate_, "Cancel", colors.panel2, colors.redLt, false, type.body, font);
        return;
    }

    const bool haveGallery = !gallery.empty();
    btnDeselect_ = {};   // only shown over the preview (set below when resultLoaded)
    btnInfoClose_ = {};  // set by renderInfo when the column is drawn
    infoRect_ = {};      // set by renderInfo when the column is drawn
    imageRect_ = {};     // same for the image itself (mask painting)
    imagePaintRect_ = {};

    // ── Expanded grid mode: the gallery takes over the whole panel body ───────
    // ── Error banner ──────────────────────────────────────────────────────────
    // The message is word-wrapped (up to 4 lines) instead of being cut to one
    // line: the pipeline's errors carry the remedy at the end of the sentence.
    // Never wider than the panel: at small window sizes a fixed-width banner
    // spilled over the settings rail.
    const JobOutcome outcome     = status.outcome();
    const bool       failed      = outcome.shown();
    const float      bannerW     = std::min(480.f, w - 24.f);
    const float      bannerLineH = static_cast<float>(type.helper) + 4.f;
    std::vector<std::string> bannerLines;
    if (failed)
        bannerLines = wrapLines(font, outcome.message, bannerW - 24.f, type.helper, 4);
    const float bannerH = 28.f + static_cast<float>(bannerLines.size()) * bannerLineH + 8.f;
    // top = banner top edge, or its vertical centre when `centred`.
    auto drawErrorBanner = [&](float top, bool centred) {
        const float bannerY = centred ? top - bannerH / 2.f : top;
        drawRect(win, {cx - bannerW / 2.f, bannerY, bannerW, bannerH}, colors.panel2, colors.redLt, metrics.borderWidth);
        drawTextC(win, font, outcome.title, colors.redLt, cx, bannerY + 8.f, type.body, true);
        float ly = bannerY + 28.f;
        for (const auto& line : bannerLines) {
            drawTextC(win, font, line, colors.muted, cx, ly, type.helper);
            ly += bannerLineH;
        }
    };

    if (galleryExpanded_ && haveGallery) {
        const sf::FloatRect area{x + 16.f, y + 16.f, w - 32.f, actionBarY - (y + 16.f) - 8.f};
        renderGallery(win, font, area);
        // The grid has no preview to put the banner under: it is drawn over the
        // bottom of the grid, so a failure (or "Nothing to detail") is not
        // silent in this view (QA pass 16, I5).
        if (failed) drawErrorBanner(area.top + area.height - bannerH - 8.f, false);
    } else {
        // ── Preview + caption + strip ─────────────────────────────────────────
        const float stripH   = haveGallery ? kStripH : 0.f;
        const float stripTop = actionBarY - stripH - (haveGallery ? 8.f : 0.f);

        if (resultLoaded) {
            const float infoH = failed ? bannerH + 8.f
                              : (!validationChips.empty() ? 30.f : 0.f);
            const float captionH  = 22.f;
            const float frameX = x + 16.f;
            const float frameY = y + 16.f;
            const float frameW = w - 32.f;
            const float frameH = std::max(120.f, stripTop - frameY - captionH - infoH);
            drawRect(win, {frameX, frameY, frameW, frameH}, colors.panel, colors.border, metrics.borderWidth);

            // Info column on the right of the frame; the image is fitted in what
            // is left. In a frame too narrow for both, the column is drawn over
            // the right part of the image instead.
            const float infoW     = showInfo ? std::min(kInfoW, frameW - 40.f) : 0.f;
            const bool  infoBeside = showInfo && frameW - infoW >= kInfoMinImageW;
            const float imgAreaW  = infoBeside ? frameW - infoW : frameW;

            const float maxImgW = imgAreaW - 24.f;
            const float maxImgH = std::max(80.f, frameH - 24.f);
            const auto  texSize = resultTexture.getSize();
            const float scale   = std::min(1.f,
                                           std::min(maxImgW / static_cast<float>(texSize.x),
                                                    maxImgH / static_cast<float>(texSize.y)));
            const float imgW    = static_cast<float>(texSize.x) * scale;
            const float imgH    = static_cast<float>(texSize.y) * scale;
            const float imgX    = frameX + (imgAreaW - imgW) / 2.f;
            const float imgY    = frameY + (frameH - imgH) / 2.f;

            if (showCheckerboard) {
                constexpr float sqSz = 16.f;
                const int cols = static_cast<int>(std::ceil(imgW / sqSz));
                const int rows = static_cast<int>(std::ceil(imgH / sqSz));
                for (int row = 0; row < rows; ++row) {
                    for (int col = 0; col < cols; ++col) {
                        const float rx = imgX + static_cast<float>(col) * sqSz;
                        const float ry = imgY + static_cast<float>(row) * sqSz;
                        const float rw = std::min(sqSz, imgX + imgW - rx);
                        const float rh = std::min(sqSz, imgY + imgH - ry);
                        const sf::Color chCol = ((row + col) % 2 == 0)
                            ? sf::Color(200, 200, 200) : sf::Color(155, 155, 155);
                        drawRect(win, {rx, ry, rw, rh}, chCol, sf::Color::Transparent, 0.f);
                    }
                }
            }

            sf::Sprite sprite(resultTexture);
            sprite.setScale(scale, scale);
            sprite.setPosition(imgX, imgY);
            win.draw(sprite);

            // ── Inpainting mask over the image, and the brush ─────────────────
            imageRect_      = {imgX, imgY, imgW, imgH};
            imagePaintRect_ = imageRect_;
            if (showInfo && !infoBeside)   // the column covers the right part of the image
                imagePaintRect_.width = std::max(0.f, frameX + frameW - infoW - imgX);
            if (maskShown && maskCanvas && maskCanvas->hasCanvas()) {
                if (!maskTextureValid_ || maskTextureRevision_ != maskCanvas->revision()
                    || maskTexture_.getSize().x != static_cast<unsigned>(maskCanvas->width())
                    || maskTexture_.getSize().y != static_cast<unsigned>(maskCanvas->height())) {
                    const auto& grey = maskCanvas->grey();
                    std::vector<sf::Uint8> rgba(grey.size() * 4, 0);
                    for (std::size_t i = 0; i < grey.size(); ++i)
                        if (grey[i]) {
                            rgba[i * 4] = 255; rgba[i * 4 + 1] = 70; rgba[i * 4 + 2] = 90; rgba[i * 4 + 3] = 120;
                        }
                    sf::Image overlay;
                    overlay.create(static_cast<unsigned>(maskCanvas->width()),
                                   static_cast<unsigned>(maskCanvas->height()), rgba.data());
                    maskTextureValid_    = maskTexture_.loadFromImage(overlay);
                    maskTexture_.setSmooth(true);
                    maskTextureRevision_ = maskCanvas->revision();
                }
                if (maskTextureValid_ && !maskCanvas->empty()) {
                    sf::Sprite maskSprite(maskTexture_);
                    maskSprite.setScale(imgW / static_cast<float>(maskCanvas->width()),
                                        imgH / static_cast<float>(maskCanvas->height()));
                    maskSprite.setPosition(imgX, imgY);
                    win.draw(maskSprite);
                }
                if (maskMode && imagePaintRect_.contains(cursor_)) {
                    const float r = brushRadiusOnCanvas() * imgW / static_cast<float>(maskCanvas->width());
                    sf::CircleShape ring(r, 48);
                    ring.setOrigin(r, r);
                    ring.setPosition(cursor_);
                    ring.setFillColor(sf::Color::Transparent);
                    ring.setOutlineThickness(1.5f);
                    ring.setOutlineColor(sf::Color(255, 255, 255, 220));
                    win.draw(ring);
                }
            } else {
                painting_ = false;
            }

            if (showInfo)
                renderInfo(win, font, {frameX + frameW - infoW, frameY, infoW, frameH});

            // Deselect (×) — unselect this image (an editing source stays). Not
            // where the Info column covers the image: it would sit against the
            // column and read as the column's own (QA pass 16, N2); a click on
            // the selected thumbnail still unselects.
            if (!showInfo || infoBeside) {
                btnDeselect_ = {frameX + frameW - infoW - 30.f, frameY + 8.f, 22.f, 22.f};
                drawButton(win, btnDeselect_, "\xc3\x97", colors.panel2, colors.muted, false, 14, font);
            }

            // ── Caption: filename · dimensions · position ─────────────────────
            std::string fname;
            if (selectedIndex >= 0 && selectedIndex < static_cast<int>(gallery.size()))
                fname = gallery[static_cast<size_t>(selectedIndex)].filename;
            char dims[48];
            // The size is the texture's: not yet the selected image's while
            // its picture is being decoded.
            if (resultPending) std::snprintf(dims, sizeof(dims), "\xe2\x80\xa6");
            else std::snprintf(dims, sizeof(dims), "%u \xc3\x97 %u", texSize.x, texSize.y);
            const std::string sep = "   \xc2\xb7   ";
            const std::string position = haveGallery && selectedIndex >= 0
                ? std::to_string(selectedIndex + 1) + " of " + std::to_string(static_cast<int>(gallery.size()))
                : std::string{};
            // The longest form that fits the frame: in a narrow panel the file
            // name goes first, then the position; the size is never cut.
            std::string caption = dims;
            for (const std::string& longer :
                 {std::string(dims) + (position.empty() ? "" : sep + position),
                  (fname.empty() ? "" : fname + sep) + dims + (position.empty() ? "" : sep + position)})
                if (fitText(font, longer, frameW, type.compact) == longer) caption = longer;
            const float captionY = frameY + frameH + 5.f;
            drawText(win, font, caption, colors.muted, frameX, captionY, type.compact);

            // ── Validation chips (below caption) ──────────────────────────────
            if (!validationChips.empty()) {
                constexpr float chipH   = 20.f;
                constexpr float chipGap = 6.f;
                const float chipsY = captionY + captionH;
                const int   n      = static_cast<int>(validationChips.size());
                const float totalGaps = static_cast<float>(n - 1) * chipGap;
                const float chipW = (frameW - totalGaps) / static_cast<float>(n);
                for (int ci = 0; ci < n; ++ci) {
                    const auto& chip = validationChips[static_cast<size_t>(ci)];
                    const float cx2  = frameX + static_cast<float>(ci) * (chipW + chipGap);
                    sf::Color borderCol = (chip.status == 0) ? colors.green
                                        : (chip.status == 1) ? colors.goldLt
                                                             : colors.redLt;
                    drawRect(win, {cx2, chipsY, chipW, chipH}, colors.panel2, borderCol, 1.f);
                    const std::string label = chip.name + ": " + chip.detail;
                    drawTextC(win, font, label, borderCol, cx2 + chipW / 2.f, chipsY + 3.f, type.helper);
                }
            }

            // Error banner below caption
            if (failed)
                drawErrorBanner(captionY + captionH, false);
        } else if (failed) {
            // Error banner with no image
            drawErrorBanner(y + h / 2.f, true);
        } else if (haveGallery) {
            drawTextC(win, font, "Select an image", colors.borderHi, cx, y + h / 2.f - 30.f, type.sectionTitle);
        } else {
            drawTextC(win, font, "No image generated yet", colors.borderHi, cx, y + h / 2.f - 20.f, type.sectionTitle);
        }

        if (haveGallery)
            renderGallery(win, font, {x + 12.f, stripTop, w - 24.f, stripH});
        else {
            btnGalleryExpand_ = {};
            btnSheet_ = {};
            thumbnailRects_.clear();
            thumbnailIndices_.clear();
            galleryRegion_ = {};
        }
    }

    // ── Action bar: Edit · Delete act on the selected result ──────────────────
    // (Generate lives at the bottom of the settings rail, not here.)
    if (resultLoaded) {
        drawRect(win, {actionBarX, actionBarY, actionBarW, actionBarH},
                 colors.panel, colors.border, metrics.borderWidth);
        const float actionLeft = actionBarX + 8.f;
        float lx = actionLeft;
        float ly = actionBarY + 11.f;
        // Top-left corner of the next button, on a new row when it does not fit.
        auto placeAction = [&](float bw) {
            if (lx > actionLeft && lx + bw > actionLeft + actionInnerW) {
                lx = actionLeft;
                ly += actionButtonH + actionRowGap;
            }
            const sf::Vector2f at{lx, ly};
            lx += bw + actionGap;
            return at;
        };
        if (showImproveButton) {
            const auto at = placeAction(actionAuxW);
            btnImprove_ = {at.x, at.y, actionAuxW, actionButtonH};
            drawButton(win, btnImprove_, "Edit", editAvailable ? colors.panel2 : colors.surfaceInset,
                       editAvailable ? colors.goldLt : colors.muted, false, type.body, font);
        } else {
            btnImprove_ = {};
        }
        auto at = placeAction(actionAuxW);
        btnDelete_ = {at.x, at.y, actionAuxW, actionButtonH};
        drawButton(win, btnDelete_, "Delete", colors.panel2, colors.redLt, false, type.body, font);
        // Info: shows / hides the generation data column. Lit while it is on.
        // No effect on the grid view, which has no preview.
        at = placeAction(actionAuxW);
        btnInfo_ = {at.x, at.y, actionAuxW, actionButtonH};
        drawButton(win, btnInfo_, "Info", showInfo ? colors.surfaceInset : colors.panel2,
                   showInfo ? colors.goldLt : colors.text, false, type.body, font);
        // Reuse: the shown image's settings go back in the settings panel. Needs
        // the generation data, so it is disabled on a file without any.
        const bool canReuse = !infoRows.empty();
        at = placeAction(actionAuxW);
        btnReuse_ = {at.x, at.y, actionAuxW, actionButtonH};
        drawButton(win, btnReuse_, "Reuse", canReuse ? colors.panel2 : colors.surfaceInset,
                   canReuse ? colors.goldLt : colors.muted, false, type.body, font);
        // Detail: the faces of the shown image redrawn into a new file. Needs
        // the image's generation data and its model (the controller says).
        at = placeAction(actionAuxW);
        btnDetail_ = {at.x, at.y, actionAuxW, actionButtonH};
        drawButton(win, btnDetail_, "Detail", detailAvailable ? colors.panel2 : colors.surfaceInset,
                   detailAvailable ? colors.goldLt : colors.muted, false, type.body, font);
        // Upscale: the shown image enlarged into a new file, with the scale
        // chosen on the small button next to it. Disabled without an upscaler.
        upscaleScale = std::clamp(upscaleScale, 1, std::max(1, upscaleMaxScale));
        at = placeAction(actionAuxW + actionLastW);
        btnUpscale_ = {at.x, at.y, actionAuxW, actionButtonH};
        drawButton(win, btnUpscale_, "Upscale", upscaleAvailable ? colors.panel2 : colors.surfaceInset,
                   upscaleAvailable ? colors.goldLt : colors.muted, false, type.body, font);
        btnUpscaleScale_ = {at.x + actionAuxW + 4.f, at.y, actionScaleW, actionButtonH};
        drawButton(win, btnUpscaleScale_, "\xc3\x97" + std::to_string(upscaleScale),
                   upscaleAvailable ? colors.panel2 : colors.surfaceInset,
                   upscaleAvailable ? colors.text : colors.muted, false, type.body, font);
        if (!upscaleAvailable || upscalerChoices.empty()) showUpscalerList = false;
        btnUpscalerList_ = {btnUpscaleScale_.left + actionScaleW + 4.f, at.y, actionChoiceW, actionButtonH};
        drawButton(win, btnUpscalerList_, showUpscalerList ? "^" : "v",
                   upscaleAvailable ? colors.panel2 : colors.surfaceInset,
                   !upscaleAvailable ? colors.muted : showUpscalerList ? colors.goldLt : colors.text,
                   false, type.body, font);
        // The list of the upscalers, above the button: the bar is at the bottom
        // of the panel. Two lines of description say what each is good at.
        upscalerListRect_ = {};
        upscalerRowRects_.clear();
        if (showUpscalerList) {
            constexpr float rowH = 56.f, listPad = 4.f;
            const float listW = std::min(430.f, actionBarW);
            const float listH = listPad * 2.f + rowH * static_cast<float>(upscalerChoices.size());
            const float listX = std::round(std::clamp(btnUpscalerList_.left + actionChoiceW - listW,
                                                      actionBarX, actionBarX + actionBarW - listW));
            const float listY = std::round(std::max(y + 4.f, btnUpscale_.top - 6.f - listH));
            upscalerListRect_ = {listX, listY, listW, listH};
            drawRect(win, upscalerListRect_, colors.panel2, colors.borderHi, 1.f);
            for (std::size_t i = 0; i < upscalerChoices.size(); ++i) {
                const sf::FloatRect row{listX, listY + listPad + rowH * static_cast<float>(i), listW, rowH};
                const bool chosen = static_cast<int>(i) == upscalerChosen;
                if (chosen) drawRect(win, {row.left + 1.f, row.top, row.width - 2.f, row.height}, colors.panel);
                drawText(win, font, fitText(font, upscalerChoices[i].name, listW - 20.f, 12),
                         chosen ? colors.goldLt : colors.text, row.left + 10.f, row.top + 5.f, 12);
                float lineY = row.top + 23.f;
                for (const std::string& line : wrapLines(font, upscalerChoices[i].description, listW - 20.f, 11, 2)) {
                    drawText(win, font, line, colors.muted, row.left + 10.f, lineY, 11);
                    lineY += 14.f;
                }
                upscalerRowRects_.push_back(row);
            }
        }
        // The notes go right of the last button, in what is left of its row.
        const float noteX = lx + 4.f;
        const float noteW = actionLeft + actionInnerW - noteX;
        const float noteY = ly + (actionButtonH - static_cast<float>(type.helper)) / 2.f - 1.f;
        btnUndoDelete_ = {};
        if (noteW < 40.f) {
            // No room for a note next to the buttons.
        } else if (!deletedNote.empty()) {
            // The image just deleted is in the trash: one click brings it back.
            const float undoW = 52.f;
            btnUndoDelete_ = {noteX, ly, undoW, actionButtonH};
            drawButton(win, btnUndoDelete_, "Undo", colors.panel2, colors.goldLt, false, type.helper, font);
            if (noteW > undoW + 48.f)
                drawText(win, font, fitText(font, "Deleted " + deletedNote, noteW - undoW - 8.f, type.helper),
                         colors.muted, noteX + undoW + 8.f, noteY, type.helper);
        } else if (!reuseNote.empty()) {
            drawText(win, font, fitText(font, reuseNote, noteW, type.helper),
                     colors.goldLt, noteX, noteY, type.helper);
        } else if (showImproveButton && !editAvailable) {
            // Full sentence when there is room, a short label at small window sizes.
            const std::string full = "Edit needs a VAE encoder \xe2\x80\x94 this model has none";
            const std::string note = fitText(font, full, noteW, type.helper) == full ? full : "No VAE encoder";
            drawText(win, font, fitText(font, note, noteW, type.helper),
                     colors.muted, noteX, noteY, type.helper);
        } else if (!upscaleAvailable) {
            drawText(win, font, fitText(font, "No upscaler installed", noteW, type.helper),
                     colors.muted, noteX, noteY, type.helper);
        } else if (!detailAvailable && !detailNote.empty()) {
            drawText(win, font, fitText(font, detailNote, noteW, type.helper),
                     colors.muted, noteX, noteY, type.helper);
        }
    } else {
        btnImprove_ = {};
        btnDelete_  = {};
        btnUndoDelete_ = {};
        btnInfo_    = {};
        btnReuse_   = {};
        btnDetail_  = {};
        btnUpscale_ = {};
        btnUpscaleScale_ = {};
        btnUpscalerList_ = {};
        upscalerListRect_ = {};
        upscalerRowRects_.clear();
        showUpscalerList = false;
    }
}

// Generation data of the shown image: the prompts word-wrapped under their
// label, the other values on one line each (label left, value right of it).
void ResultPanel::renderInfo(sf::RenderWindow& win, sf::Font& font, const sf::FloatRect& area) {
    const auto& theme  = Theme::instance();
    const auto& colors = theme.colors();
    const auto& type   = theme.typography();

    drawRect(win, area, colors.panel2, colors.border, theme.metrics().borderWidth);

    constexpr float pad    = 12.f;
    constexpr float labelW = 62.f;
    const float textX  = area.left + pad;
    const float textW  = area.width - 2.f * pad;
    const float lineH  = static_cast<float>(type.compact) + 5.f;
    const float labelH = static_cast<float>(type.helper) + 6.f;

    // Header: the column's name and its own × (it closes the column, as the
    // Info button does). The rows start under it.
    constexpr float headerH = 30.f;
    drawText(win, font, "INFO", colors.muted, textX, area.top + 10.f, type.helper);
    btnInfoClose_ = {area.left + area.width - 30.f, area.top + 5.f, 22.f, 22.f};
    drawButton(win, btnInfoClose_, "\xc3\x97", colors.panel2, colors.muted, false, 14, font);
    const float top = area.top + headerH;
    float ty = top + 4.f;

    if (infoRows.empty()) {
        for (const auto& line : wrapLines(font, "No generation data in this file", textW, type.compact, 3)) {
            drawText(win, font, line, colors.muted, textX, ty, type.compact);
            ty += lineH;
        }
        return;
    }

    // Every row is laid out whole (a long prompt on as many lines as it takes);
    // when that is taller than the column, the wheel scrolls it.
    struct Line { std::string text; float x, y; sf::Color color; unsigned size; };
    std::vector<Line> lines;
    float cy = 0.f;   // from the top of the content
    for (const auto& row : infoRows) {
        if (row.block) {
            lines.push_back({row.label, textX, cy, colors.muted, type.helper});
            cy += labelH;
            for (const auto& line : wrapLines(font, row.value, textW, type.compact, kInfoMaxLines)) {
                lines.push_back({line, textX, cy, colors.text, type.compact});
                cy += lineH;
            }
            cy += 6.f;
        } else {
            // A one-line row whose value is too long (hires with an upscaler, an
            // edit's source file) goes on under the value, whole.
            lines.push_back({row.label, textX, cy + 1.f, colors.muted, type.helper});
            const auto value = wrapLines(font, row.value, textW - labelW, type.compact, kInfoMaxLines);
            if (value.empty()) cy += lineH;   // no value: the label alone
            for (const auto& line : value) {
                lines.push_back({line, textX + labelW, cy, colors.text, type.compact});
                cy += lineH;
            }
        }
    }

    // The visible part, on whole pixels so the text stays sharp in the view.
    const sf::FloatRect clip{std::round(area.left) + 1.f, std::round(top + 4.f),
                             std::round(area.width) - 2.f, std::round(area.height - headerH - 4.f - pad)};
    infoRect_      = area;
    if (infoScrollFor_ != displayedImagePath) {   // another image: back to the top
        infoScrollFor_ = displayedImagePath;
        infoScroll_    = 0.f;
    }
    infoScrollMax_ = std::max(0.f, std::ceil(cy - clip.height));
    infoScroll_    = std::clamp(infoScroll_, 0.f, infoScrollMax_);

    const sf::View     prevView = win.getView();
    const sf::Vector2u wsz      = win.getSize();
    sf::View view(clip);
    view.setViewport(sf::FloatRect(clip.left / static_cast<float>(wsz.x), clip.top / static_cast<float>(wsz.y),
                                   clip.width / static_cast<float>(wsz.x), clip.height / static_cast<float>(wsz.y)));
    win.setView(view);
    for (const auto& l : lines) {
        const float ly = clip.top + l.y - infoScroll_;
        if (ly + lineH < clip.top || ly > clip.top + clip.height) continue;
        drawText(win, font, l.text, l.color, l.x, ly, l.size);
    }
    win.setView(prevView);

    if (infoScrollMax_ > 0.f) {
        const float trackH = clip.height;
        const float thumbH = std::max(24.f, trackH * (clip.height / (clip.height + infoScrollMax_)));
        const float t      = infoScroll_ / infoScrollMax_;
        drawRect(win, {area.left + area.width - 5.f, clip.top + t * (trackH - thumbH), 3.f, thumbH},
                 colors.border, sf::Color::Transparent, 0.f);
    }
}

void ResultPanel::renderGallery(sf::RenderWindow& win, sf::Font& font, const sf::FloatRect& area) {
    const auto& theme  = Theme::instance();
    const auto& colors = theme.colors();

    drawRect(win, area, colors.panel2, colors.border, 1.f);

    // Header row: label · count · expand/collapse toggle
    const std::string count = (selectedIndex >= 0)
        ? std::to_string(selectedIndex + 1) + " / " + std::to_string(static_cast<int>(gallery.size()))
        : std::to_string(static_cast<int>(gallery.size())) + " images";
    btnGalleryExpand_ = {area.left + area.width - 96.f, area.top + 5.f, 86.f, 20.f};
    drawButton(win, btnGalleryExpand_, galleryExpanded_ ? "Collapse" : "Grid view",
               colors.surfaceInset, colors.text, false, 11, font);
    drawTextR(win, font, count, colors.gold, btnGalleryExpand_.left - 12.f, area.top + 10.f, 10);
    const float countW = measureText(font, count, 10);
    // The label gives way to the count in a narrow window: the two were drawn
    // over each other at the narrowest width (QA pass 16, N2).
    if (btnGalleryExpand_.left - 12.f - countW >= area.left + 12.f + measureText(font, "GALLERY", 10) + 8.f)
        drawText(win, font, "GALLERY", colors.muted, area.left + 12.f, area.top + 10.f, 10);
    // Contact sheet: a button once an image is marked (it needs two), else a
    // line that says how to mark, when there is room for it.
    const float sheetRight = btnGalleryExpand_.left - 12.f - countW - 12.f;
    const int marked = static_cast<int>(markedPaths.size());
    if (marked > 0) {
        btnSheet_ = {sheetRight - 86.f, area.top + 5.f, 86.f, 20.f};
        drawButton(win, btnSheet_, "Sheet (" + std::to_string(marked) + ")", colors.surfaceInset,
                   marked >= 2 ? colors.blueLt : colors.muted, false, 11, font);
    } else {
        btnSheet_ = {};
        const std::string hint = "Ctrl+click marks images for a contact sheet";
        if (galleryExpanded_ && sheetRight - (area.left + 80.f) > measureText(font, hint, 10))
            drawTextR(win, font, hint, colors.muted, sheetRight, area.top + 10.f, 10);
    }

    const sf::FloatRect content{area.left + 10.f, area.top + kHeaderH,
                                area.width - 20.f, area.height - kHeaderH - 8.f};
    thumbnailRects_.clear();
    thumbnailIndices_.clear();
    galleryRegion_ = content;

    const int n = static_cast<int>(gallery.size());
    const float step = kThumb + kThumbGap;

    // Layout metrics differ per mode; both scroll along one axis via galleryScroll_.
    int cols = 1;
    galleryCols_ = 0;
    if (galleryExpanded_) {
        cols = std::max(1, static_cast<int>((content.width + kThumbGap) / step));
        galleryCols_ = cols;
        const int rows = (n + cols - 1) / cols;
        const float totalH = static_cast<float>(rows) * step - kThumbGap;
        galleryScrollMax_ = std::max(0.f, totalH - content.height);
    } else {
        const float totalW = static_cast<float>(n) * step - kThumbGap;
        galleryScrollMax_ = std::max(0.f, totalW - content.width);
    }

    // Bring the selection into view once, when it changes (don't fight user scroll).
    if (selectedIndex >= 0 && selectedIndex != lastSelectedIndex_) {
        if (galleryExpanded_) {
            const int   selRow = selectedIndex / cols;
            const float selY   = static_cast<float>(selRow) * step;
            if (selY < galleryScroll_) galleryScroll_ = selY;
            else if (selY + kThumb > galleryScroll_ + content.height)
                galleryScroll_ = selY + kThumb - content.height;
        } else {
            const float selX = static_cast<float>(selectedIndex) * step;
            if (selX < galleryScroll_) galleryScroll_ = selX;
            else if (selX + kThumb > galleryScroll_ + content.width)
                galleryScroll_ = selX + kThumb - content.width;
        }
    }
    lastSelectedIndex_ = selectedIndex;
    galleryScroll_ = std::clamp(galleryScroll_, 0.f, galleryScrollMax_);

    // Clip drawing to the content region so scrolled thumbnails don't overdraw.
    const sf::View prevView = win.getView();
    const sf::Vector2f wsz(static_cast<float>(win.getSize().x), static_cast<float>(win.getSize().y));
    sf::View clip(sf::FloatRect(content.left, content.top, content.width, content.height));
    clip.setViewport(sf::FloatRect(content.left / wsz.x, content.top / wsz.y,
                                   content.width / wsz.x, content.height / wsz.y));
    win.setView(clip);

    const float rowY0 = content.top + (galleryExpanded_ ? 0.f : (content.height - kThumb) / 2.f);
    for (int i = 0; i < n; ++i) {
        float tx, ty;
        if (galleryExpanded_) {
            tx = content.left + static_cast<float>(i % cols) * step;
            const int row = i / cols;
            ty = rowY0 + static_cast<float>(row) * step - galleryScroll_;
            if (ty + kThumb < content.top || ty > content.top + content.height) continue;
        } else {
            tx = content.left + static_cast<float>(i) * step - galleryScroll_;
            ty = rowY0;
            if (tx + kThumb < content.left || tx > content.left + content.width) continue;
        }

        const sf::FloatRect thumbRect{tx, ty, kThumb, kThumb};
        thumbnailRects_.push_back(thumbRect);
        thumbnailIndices_.push_back(i);

        const bool selected = (i == selectedIndex);
        const auto& item = gallery[static_cast<size_t>(i)];
        drawRect(win, thumbRect, colors.panel, selected ? colors.gold : colors.border, selected ? 2.f : 1.f);

        if (item.thumbnail && item.thumbnail->getSize().x > 0 && item.thumbnail->getSize().y > 0) {
            const float sc = std::min((kThumb - 8.f) / static_cast<float>(item.thumbnail->getSize().x),
                                      (kThumb - 8.f) / static_cast<float>(item.thumbnail->getSize().y));
            sf::Sprite thumb(*item.thumbnail);
            thumb.setScale(sc, sc);
            const float dw = static_cast<float>(item.thumbnail->getSize().x) * sc;
            const float dh = static_cast<float>(item.thumbnail->getSize().y) * sc;
            thumb.setPosition(tx + (kThumb - dw) / 2.f, ty + (kThumb - dh) / 2.f);
            win.draw(thumb);
        } else {
            drawTextC(win, font, "No preview", colors.muted, tx + kThumb / 2.f, ty + kThumb / 2.f - 6.f, 10);
        }

        // Marked for a contact sheet: a frame and its place in the sheet.
        const auto mark = std::find(markedPaths.begin(), markedPaths.end(), item.path);
        if (mark != markedPaths.end()) {
            drawRect(win, {tx + 2.f, ty + 2.f, kThumb - 4.f, kThumb - 4.f}, sf::Color::Transparent, colors.blueLt, 2.f);
            const sf::FloatRect badge{tx + 5.f, ty + 5.f, 17.f, 15.f};
            drawRect(win, badge, colors.blueLt, sf::Color::Transparent, 0.f);
            drawTextC(win, font, std::to_string(mark - markedPaths.begin() + 1), colors.surfaceInset,
                      badge.left + badge.width / 2.f, badge.top + 1.f, 10, true);
        }

        if (selected) {
            const sf::FloatRect tick{tx + kThumb - 20.f, ty + kThumb - 20.f, 15.f, 15.f};
            drawRect(win, tick, colors.gold, sf::Color::Transparent, 0.f);
            drawTextC(win, font, "\xe2\x9c\x93", colors.surfaceInset,
                      tick.left + tick.width / 2.f, tick.top + 1.f, 11, true);
        }
    }

    win.setView(prevView);

    // Scrollbar hint when content overflows.
    if (galleryScrollMax_ > 0.f) {
        if (galleryExpanded_) {
            const float trackH = content.height;
            const float thumbH = std::max(24.f, trackH * (content.height / (content.height + galleryScrollMax_)));
            const float t = galleryScroll_ / galleryScrollMax_;
            const float sy = content.top + t * (trackH - thumbH);
            drawRect(win, {area.left + area.width - 5.f, sy, 3.f, thumbH}, colors.border, sf::Color::Transparent, 0.f);
        } else {
            const float trackW = content.width;
            const float thumbW = std::max(24.f, trackW * (content.width / (content.width + galleryScrollMax_)));
            const float t = galleryScroll_ / galleryScrollMax_;
            const float sx = content.left + t * (trackW - thumbW);
            drawRect(win, {sx, content.top + content.height + 2.f, thumbW, 3.f}, colors.border, sf::Color::Transparent, 0.f);
        }
    }
}

sf::Vector2f ResultPanel::toCanvas(sf::Vector2f screen) const {
    if (imageRect_.width <= 0.f || imageRect_.height <= 0.f) return {};
    return {(screen.x - imageRect_.left) / imageRect_.width * static_cast<float>(maskCanvas->width()),
            (screen.y - imageRect_.top) / imageRect_.height * static_cast<float>(maskCanvas->height())};
}

float ResultPanel::brushRadiusOnCanvas() const {
    return std::max(1.f, maskBrush * static_cast<float>(std::min(maskCanvas->width(), maskCanvas->height())));
}

// The first canvas column the Info column hides, when it covers the right part
// of the image: a stroke, however it got there, paints nothing from it on.
int ResultPanel::paintEndX() const {
    if (imageRect_.width <= 0.f || imagePaintRect_.width >= imageRect_.width) return maskCanvas->width();
    return static_cast<int>(std::floor(imagePaintRect_.width / imageRect_.width
                                       * static_cast<float>(maskCanvas->width())));
}

bool ResultPanel::isGalleryKey(sf::Keyboard::Key key) {
    return key == sf::Keyboard::Left || key == sf::Keyboard::Right || key == sf::Keyboard::Up
           || key == sf::Keyboard::Down || key == sf::Keyboard::Home || key == sf::Keyboard::End;
}

bool ResultPanel::handleEvent(const sf::Event& e) {
    // ── Keys of the gallery: Left / Right, Up / Down in the grid, Home / End ──
    // (gallery::moveSelection). The controller shows the newly selected image.
    if (e.type == sf::Event::KeyPressed) {
        if (!isGalleryKey(e.key.code) || e.key.control || e.key.alt || e.key.system) return false;
        if (generating || gallery.empty()) return false;
        gallery::Step step = gallery::Step::Next;
        switch (e.key.code) {
            case sf::Keyboard::Left:  step = gallery::Step::Previous; break;
            case sf::Keyboard::Right: step = gallery::Step::Next;     break;
            case sf::Keyboard::Up:    step = gallery::Step::RowUp;    break;
            case sf::Keyboard::Down:  step = gallery::Step::RowDown;  break;
            case sf::Keyboard::Home:  step = gallery::Step::First;    break;
            default:                  step = gallery::Step::Last;     break;
        }
        const int next = gallery::moveSelection(selectedIndex, static_cast<int>(gallery.size()),
                                                galleryCols_, step);
        if (next < 0 || next == selectedIndex) return false;
        selectedIndex = next;
        return true;
    }

    // ── Mask painting: left drag paints, right drag erases ───────────────────
    if (e.type == sf::Event::MouseMoved) {
        cursor_ = {static_cast<float>(e.mouseMove.x), static_cast<float>(e.mouseMove.y)};
        if (painting_) {
            if (maskMode && !generating && maskCanvas && maskCanvas->hasCanvas()) {
                const sf::Vector2f a = toCanvas(paintLast_), b = toCanvas(cursor_);
                maskCanvas->stroke(a.x, a.y, b.x, b.y, brushRadiusOnCanvas(), !paintErases_, paintEndX());
                paintLast_ = cursor_;
            } else {
                painting_ = false;
            }
            return true;
        }
        return false;
    }
    if (e.type == sf::Event::MouseButtonReleased) {
        const bool was = painting_;
        painting_ = false;
        return was;
    }
    if (e.type == sf::Event::MouseButtonPressed && maskMode && !generating && maskCanvas && maskCanvas->hasCanvas()
        && (e.mouseButton.button == sf::Mouse::Left || e.mouseButton.button == sf::Mouse::Right)) {
        const sf::Vector2f pos{static_cast<float>(e.mouseButton.x), static_cast<float>(e.mouseButton.y)};
        if (imagePaintRect_.contains(pos) && !btnDeselect_.contains(pos)) {
            painting_    = true;
            paintErases_ = e.mouseButton.button == sf::Mouse::Right;
            paintLast_   = cursor_ = pos;
            const sf::Vector2f c = toCanvas(pos);
            maskCanvas->stroke(c.x, c.y, c.x, c.y, brushRadiusOnCanvas(), !paintErases_, paintEndX());
            return true;
        }
    }

    // Wheel over the gallery region scrolls it (horizontal strip / vertical grid).
    if (e.type == sf::Event::MouseWheelScrolled) {
        const sf::Vector2f pos{static_cast<float>(e.mouseWheelScroll.x),
                               static_cast<float>(e.mouseWheelScroll.y)};
        // Over the Info column: its own scroll, when its content is taller.
        if (!generating && infoRect_.contains(pos)) {
            infoScroll_ = std::clamp(infoScroll_ - e.mouseWheelScroll.delta * 48.f, 0.f, infoScrollMax_);
            return true;
        }
        if (!generating && !gallery.empty() && galleryRegion_.contains(pos) && galleryScrollMax_ > 0.f) {
            galleryScroll_ = std::clamp(galleryScroll_ - e.mouseWheelScroll.delta * 48.f,
                                        0.f, galleryScrollMax_);
            return true;
        }
        return false;
    }

    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left) {
        const sf::Vector2f pos{static_cast<float>(e.mouseButton.x),
                               static_cast<float>(e.mouseButton.y)};
        if (!rect_.contains(pos)) return false;

        if (generating) {
            if (btnCancelGenerate_.contains(pos)) {
                cancelRequested = true;
                generating = false;
            }
            return true;
        }

        // The open list of the upscalers is over the image and the gallery: a
        // click on a row chooses it, anywhere else on the list does nothing.
        if (showUpscalerList && upscalerListRect_.contains(pos)) {
            for (std::size_t i = 0; i < upscalerRowRects_.size(); ++i)
                if (upscalerRowRects_[i].contains(pos)) {
                    upscalerPicked   = static_cast<int>(i);
                    showUpscalerList = false;
                }
            return true;
        }
        if (btnUpscalerList_.contains(pos)) {
            if (upscaleAvailable && !upscalerChoices.empty()) showUpscalerList = !showUpscalerList;
            return true;
        }

        if (btnGalleryExpand_.contains(pos)) {
            galleryExpanded_ = !galleryExpanded_;
            galleryScroll_ = 0.f;
            lastSelectedIndex_ = -1;   // re-scroll selection into view in the new mode
            return true;
        }
        if (btnSheet_.contains(pos)) {
            if (markedPaths.size() >= 2) sheetRequested = true;
            return true;
        }
        if (btnInfoClose_.contains(pos)) { showInfo = false; return true; }
        if (btnDeselect_.contains(pos)) {
            selectedIndex = -1;
            deselectRequested = true;
            return true;
        }
        if (btnImprove_.contains(pos)) { if (editAvailable && !resultPending) improveRequested = true; return true; }
        if (btnDelete_.contains(pos))  { deleteRequested  = true; return true; }
        if (btnUndoDelete_.contains(pos)) { undoDeleteRequested = true; return true; }
        if (btnInfo_.contains(pos))    { showInfo = !showInfo; return true; }
        if (btnReuse_.contains(pos))   { if (!infoRows.empty()) reuseRequested = true; return true; }
        if (btnDetail_.contains(pos))  { if (detailAvailable && !resultPending) detailRequested = true; return true; }
        if (btnUpscale_.contains(pos)) { if (upscaleAvailable && !resultPending) upscaleRequested = true; return true; }
        if (btnUpscaleScale_.contains(pos)) {
            // x2 and the upscaler's own scale, in turn (a x2 upscaler has one choice).
            if (upscaleAvailable && upscaleMaxScale > 2)
                upscaleScale = upscaleScale == 2 ? upscaleMaxScale : 2;
            return true;
        }

        for (size_t i = 0; i < thumbnailRects_.size(); ++i) {
            if (thumbnailRects_[i].contains(pos)) {
                // Ctrl+click marks the image for a contact sheet, or takes its
                // mark away; the selection stays.
                if (sf::Keyboard::isKeyPressed(sf::Keyboard::LControl)
                    || sf::Keyboard::isKeyPressed(sf::Keyboard::RControl)) {
                    const std::string& path = gallery[static_cast<size_t>(thumbnailIndices_[i])].path;
                    const auto mark = std::find(markedPaths.begin(), markedPaths.end(), path);
                    if (mark != markedPaths.end()) markedPaths.erase(mark);
                    else if (static_cast<int>(markedPaths.size()) < sheet::kMaxImages) markedPaths.push_back(path);
                    return true;
                }
                // Clicking the already-selected thumbnail deselects it (exits edit mode).
                if (thumbnailIndices_[i] == selectedIndex) {
                    selectedIndex = -1;
                    deselectRequested = true;
                } else {
                    selectedIndex = thumbnailIndices_[i];
                }
                return true;
            }
        }
    }
    return false;
}

std::string ResultPanel::getSelectedImagePath() const {
    if (selectedIndex < 0 || selectedIndex >= static_cast<int>(gallery.size()))
        return {};
    return gallery[static_cast<size_t>(selectedIndex)].path;
}
