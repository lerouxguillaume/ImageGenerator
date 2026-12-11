#include "SettingsPanel.hpp"
#include "../../family/ModelFamily.hpp"
#include "../Buttons.hpp"
#include "../Helpers.hpp"
#include "../Theme.h"
#include "../../prompt/PromptCompiler.hpp"
#include "../../prompt/PromptParser.hpp"
#include "../../prompt/WeightLabel.hpp"
#include "../../sampling/SdSampler.hpp"
#include "../../inpaint/InpaintMask.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>

#include <SFML/Window/Clipboard.hpp>

using Helpers::drawRect;
using Helpers::drawText;
using Helpers::drawTextC;
using Helpers::drawTextR;
using Helpers::fitText;
using Helpers::wrapLines;

void SettingsPanel::setRect(const sf::FloatRect& rect) {
    rect_ = rect;
}

std::string SettingsPanel::getSelectedModelDir() const {
    const auto* m = currentModel();
    return m ? m->path : std::string{};
}

sf::FloatRect SettingsPanel::getRect() const {
    return rect_;
}

// ── Prompt: Classic / Blocks ──────────────────────────────────────────────────

namespace {
prompt_blocks::Texts blockTexts(const std::array<MultiLineTextArea, prompt_blocks::kCount>& areas) {
    prompt_blocks::Texts t;
    for (std::size_t i = 0; i < areas.size(); ++i) t[i] = areas[i].getText();
    return t;
}
} // namespace

std::vector<MultiLineTextArea*> SettingsPanel::promptAreas() {
    std::vector<MultiLineTextArea*> areas;
    if (blocksMode()) for (auto& a : blockAreas) areas.push_back(&a);
    else            areas.push_back(&positiveArea);
    areas.push_back(&negativeArea);
    // The REGIONS card is under the PROMPT card: its fields come after.
    if (regionsOn)
        for (int i = 0; i < region::partCount(regionLayout); ++i)
            areas.push_back(&regionAreas[static_cast<std::size_t>(i)]);
    return areas;
}

// ── Regions ───────────────────────────────────────────────────────────────────

region::Card SettingsPanel::regionCard() const {
    region::Card card;
    card.layout = regionLayout;
    for (std::size_t i = 0; i < regionAreas.size(); ++i) card.texts[i] = regionAreas[i].getText();
    return card;
}

void SettingsPanel::setRegionCard(const region::Card& card) {
    for (std::size_t i = 0; i < regionAreas.size(); ++i) {
        regionAreas[i].setText(card.texts[i]);
        regionAreas[i].setActive(false);
    }
    regionLayout = card.layout;
    regionsOn    = true;
}

void SettingsPanel::setRegionsOn(bool on) {
    regionsOn = on;
    if (!on) for (auto& a : regionAreas) a.setActive(false);
}

void SettingsPanel::setRegionLayout(region::Layout layout) {
    // The texts follow their part, not their place (region::withLayout): only
    // the fields whose text changes are written, the others keep their caret.
    const region::Card before = regionCard();
    const region::Card after  = region::withLayout(before, layout);
    for (std::size_t i = 0; i < regionAreas.size(); ++i)
        if (after.texts[i] != before.texts[i]) {
            regionAreas[i].setText(after.texts[i]);
            regionAreas[i].setActive(false);
        }
    regionLayout = layout;
    // A field the layout does not show cannot keep the focus.
    for (std::size_t i = static_cast<std::size_t>(region::partCount(layout)); i < regionAreas.size(); ++i)
        regionAreas[i].setActive(false);
}

prompt_blocks::Fields SettingsPanel::promptFields() const {
    return {positiveArea.getText(), blockTexts(blockAreas), negativeArea.getText()};
}

void SettingsPanel::writePromptFields(const prompt_blocks::Fields& f) {
    const auto write = [](MultiLineTextArea& area, const std::string& text) {
        if (area.getText() != text) area.setText(text);
    };
    write(positiveArea, f.classic);
    for (std::size_t i = 0; i < blockAreas.size(); ++i) write(blockAreas[i], f.blocks[i]);
    write(negativeArea, f.negative);
}

std::string SettingsPanel::positiveText() const { return promptForm_.positiveText(promptFields()); }

Prompt SettingsPanel::promptDsl() const { return promptForm_.prompt(promptFields()); }

void SettingsPanel::setPrompt(const Prompt& p) {
    writePromptFields(promptForm_.load(p));
    if (blocksMode()) positiveArea.setActive(false);
    else              for (auto& a : blockAreas) a.setActive(false);
}

void SettingsPanel::setClassicPrompt(const std::string& positive, const std::string& negative) {
    writePromptFields(promptForm_.loadClassic(positive, negative));
    for (auto& a : blockAreas) a.setActive(false);
}

void SettingsPanel::setPositiveKeepingForm(const std::string& positive) {
    writePromptFields(promptForm_.withPositive(promptFields(), positive));
}

void SettingsPanel::setBlocksMode(bool on) {
    if (on == blocksMode()) return;
    const bool hadFocus = promptFieldActive() && !negativeArea.isActive();
    writePromptFields(promptForm_.switchTo(on, promptFields()));
    if (on) {
        positiveArea.setActive(false);
        if (hadFocus) blockAreas[0].setActive(true);
    } else {
        for (auto& a : blockAreas) a.setActive(false);
        if (hadFocus) positiveArea.setActive(true);
    }
}

bool SettingsPanel::promptFieldActive() const {
    if (positiveArea.isActive() || negativeArea.isActive()) return true;
    const auto active = [](const MultiLineTextArea& a) { return a.isActive(); };
    return std::any_of(blockAreas.begin(), blockAreas.end(), active)
        || std::any_of(regionAreas.begin(), regionAreas.end(), active);
}

void SettingsPanel::clearPromptFocus() {
    positiveArea.setActive(false);
    negativeArea.setActive(false);
    for (auto& a : blockAreas) a.setActive(false);
    for (auto& a : regionAreas) a.setActive(false);
}

// ── Draw helpers ──────────────────────────────────────────────────────────────

// The slider's handle: drawn by drawSlider, hit-tested in the click handler.
namespace {
constexpr float kSliderThumbW = 12.f;
constexpr float kSliderThumbH = 18.f;
}

void SettingsPanel::drawSlider(sf::RenderWindow& win, sf::Font& font,
                               const sf::FloatRect& track, float normalised,
                               const std::string& label, const std::string& valueStr) {
    const auto& theme = Theme::instance();
    const auto& colors = theme.colors();
    const auto& metrics = theme.metrics();
    const auto& type = theme.typography();
    constexpr float visualH = 6.f;
    constexpr float thumbW  = kSliderThumbW;
    constexpr float thumbH  = kSliderThumbH;

    const float barY = track.top + (track.height - visualH) / 2.f;
    drawRect(win, {track.left, barY, track.width, visualH}, colors.surfaceInset, colors.border, metrics.borderWidth);
    if (normalised > 0.f)
        drawRect(win, {track.left, barY, track.width * normalised, visualH}, colors.gold);

    const float thumbX = track.left + track.width * normalised - thumbW / 2.f;
    const float thumbY = track.top  + (track.height - thumbH)  / 2.f;
    drawRect(win, {thumbX, thumbY, thumbW, thumbH}, colors.goldLt, colors.border, metrics.borderWidth);

    drawText(win,  font, label,    colors.muted,  track.left,               track.top - 13.f, type.compact);
    drawTextR(win, font, valueStr, colors.goldLt, track.left + track.width, track.top - 13.f, type.compact);
}

SingleLineTextField SettingsPanel::newLoraScaleField() {
    SingleLineTextField f{8, text_input::decimal};
    f.setText("1");
    return f;
}

imagesize::Size SettingsPanel::runSize() const {
    imagesize::SizeInput in;
    in.family  = currentModelType();
    in.own     = imagesize::native(in.family);
    in.capable = currentCapable();
    in.edit    = !generationParams.initImagePath.empty();
    in.asked   = imagesize::askedOf({generationParams.width, generationParams.height}, in.edit, in.capable)
                     .value_or(imagesize::Size{});
    in.source  = editSourceSize;
    in.extend  = generationParams.extend;
    return imagesize::runSize(in).size;
}

imagesize::HiresRun SettingsPanel::hiresNow() const {
    imagesize::HiresInput in;
    const auto& hires = generationParams.hires;
    in.enabled = hires.enabled;
    in.scale   = hires.scale;
    in.mode    = hires.mode;
    in.family  = currentModelType();
    in.capable = currentCapable();
    in.upscalerInstalled = upscalerAvailable;
    in.edit    = !generationParams.initImagePath.empty();
    in.base    = runSize();
    return imagesize::hiresRun(in);
}

float SettingsPanel::hiresScaleMax() const { return hiresNow().sliderMax; }

imagesize::Size SettingsPanel::typedSize() const {
    const ModelType type = currentModelType();
    const imagesize::Size now = imagesize::effective({generationParams.width, generationParams.height}, type);
    auto typed = [](const SingleLineTextField& f, int fallback) {
        try { const int v = std::stoi(f.text()); return v > 0 ? v : fallback; }
        catch (const std::exception&) { return fallback; }
    };
    return imagesize::snap({typed(sizeWField, now.w), typed(sizeHField, now.h)}, type);
}

void SettingsPanel::commitSizeFields() {
    if (sizeFieldActive == 0) return;
    const imagesize::Size s = typedSize();
    sizeFieldActive = 0;
    generationParams.width  = s.w;
    generationParams.height = s.h;
}

void SettingsPanel::commitColourFields() {
    if (colourFieldActive == 0) return;
    const int field = colourFieldActive;
    colourFieldActive = 0;
    if (field == 1) {
        if (const auto colour = inpaint::colourFromHex(fillColourField.text()))
            generationParams.maskFillColour = *colour;
    } else {
        if (const auto colour = inpaint::colourFromHex(recolourField.text())) recolourColour = *colour;
    }
}

namespace {

SingleLineTextField::Style numericFieldStyle() {
    const auto& colors = Theme::instance().colors();
    return {colors.surfaceInset, colors.border, colors.borderHi, colors.text, colors.goldLt};
}

} // namespace

// ── Render ────────────────────────────────────────────────────────────────────

void SettingsPanel::render(sf::RenderWindow& win, sf::Font& font) {
    const auto& theme = Theme::instance();
    const auto& colors = theme.colors();
    const auto& metrics = theme.metrics();
    const float x  = rect_.left;
    const float pw = rect_.width;       // panel width
    const float pad  = static_cast<float>(metrics.pad);

    // Panel background with right border
    drawRect(win, rect_, colors.panel2, colors.border, metrics.borderWidth);
    drawRect(win, {x + 1.f, rect_.top + 1.f, pw - 2.f, rect_.height - 2.f}, colors.panel, sf::Color::Transparent, 0.f);

    // Card geometry: cards are inset from the rail edges; content is inset again.
    const float cardX = x + pad;
    const float cardW = pw - pad * 2.f;
    const float cinX  = cardX + 12.f;   // inner content x
    const float cinW  = cardW - 24.f;   // inner content width
    constexpr float cardGap = 10.f;

    // Uppercase micro-label + framed body. Returns the content-start y (below header).
    auto drawCard = [&](float top, float h, const std::string& title) -> float {
        drawRect(win, {cardX, top, cardW, h}, colors.panel2, colors.border, metrics.borderWidth);
        drawText(win, font, title, colors.muted, cinX, top + 11.f, 10);
        return top + 32.f;
    };
    // Rectangular pill toggle (SFML has no rounded rects; matches the app's style).
    auto drawSwitch = [&](const sf::FloatRect& box, bool on, bool enabled) {
        drawRect(win, box, on ? colors.panel : colors.surfaceInset,
                 on ? colors.borderHi : colors.border, 1.f);
        const float knob = box.height - 4.f;
        const float kx   = on ? box.left + box.width - knob - 2.f : box.left + 2.f;
        drawRect(win, {kx, box.top + 2.f, knob, knob},
                 on ? colors.gold : (enabled ? colors.muted : colors.border),
                 sf::Color::Transparent, 0.f);
    };

    // ── Scrollable body ───────────────────────────────────────────────────────
    // The Generate button is pinned to the rail bottom and stays visible; the
    // rest of the rail scrolls beneath it. Drawing is clipped to the body region
    // so scrolled cards never overdraw the button strip, and -scrollY_ is baked
    // into every y — so the stored hit rects are already in screen coordinates
    // and hit-testing needs no offset (mirrors ResultPanel's gallery scroll).
    constexpr float genH   = 44.f;
    const float bodyBottom = rect_.top + rect_.height - genH - pad * 2.f;
    bodyRegion_ = {x, rect_.top, pw, bodyBottom - rect_.top};

    scrollY_ = std::clamp(scrollY_, 0.f, scrollMax_);

    const sf::View   prevView = win.getView();
    const sf::Vector2f wsz(static_cast<float>(win.getSize().x),
                           static_cast<float>(win.getSize().y));
    sf::View clip(bodyRegion_);
    clip.setViewport({bodyRegion_.left / wsz.x, bodyRegion_.top / wsz.y,
                      bodyRegion_.width / wsz.x, bodyRegion_.height / wsz.y});
    win.setView(clip);

    float y = rect_.top + pad + 2.f - scrollY_;

    // ── Model & LoRA card ─────────────────────────────────────────────────────
    {
        const float top   = y;
        const float inner = drawCard(top, 106.f, "MODEL & LORA");
        const models::Entry* selected = currentModel();

        // Full-width dropdown styled as an input, with an inline arch badge.
        btnModelDropdown_ = {cinX, inner, cinW, 30.f};
        drawRect(win, btnModelDropdown_, colors.surfaceInset,
                 showModelDropdown ? colors.borderHi : colors.border, 1.f);
        // Reserve the right side for the arch badge + arrow; a long display name
        // is ellipsized instead of running over them and out of the card.
        const std::string dn = fitText(font,
            selected ? selected->displayName : "(no models \xe2\x80\x94 import one from the menu)",
            cinW - 20.f - (selected ? 70.f : 24.f), 13);
        drawText(win, font, dn, showModelDropdown ? colors.goldLt : (selected ? colors.text : colors.muted),
                 cinX + 10.f, inner + 8.f, 13);
        // ASCII arrow: the UI font has no U+25BE/U+25B4 glyphs (rendered as tofu).
        drawTextR(win, font, showModelDropdown ? "^" : "v",
                  colors.muted, cinX + cinW - 10.f, inner + 8.f, 11);
        if (selected) {
            const std::string badge = modelfamily::of(selected->type).name;
            drawTextR(win, font, badge, colors.gold, cinX + cinW - 26.f, inner + 8.f, 10);
        }

        const float ly = inner + 38.f;
        if (currentModelLoraCompatible()) {
            const int numSel = tickedLoraCount();
            btnLoraPanel_ = {cinX, ly, 150.f, 26.f};
            drawButton(win, btnLoraPanel_, "LoRA (" + std::to_string(numSel) + ")",
                       colors.surfaceInset, showLoraPanel ? colors.goldLt : colors.text, false, 12, font);
        } else {
            btnLoraPanel_ = {};
            showLoraPanel = false;
            activeLoraScaleIdx = -1;   // never leave keyboard focus in a hidden field
            drawText(win, font, "No LoRA for this model", colors.muted, cinX, ly + 6.f, 11);
        }
        // Registered models whose folder is missing: right of the LoRA button.
        if (const auto& unavailable = modelSelection.unavailable(); !unavailable.empty()) {
            const std::string note = unavailable.size() == 1
                ? "Unavailable: " + unavailable.front() + " (folder missing)"
                : std::to_string(unavailable.size()) + " models unavailable (folders missing)";
            drawTextR(win, font, fitText(font, note, cinW - 150.f - 12.f, 11),
                      colors.muted, cinX + cinW, ly + 6.f, 11);
        }
        y = top + 106.f + cardGap;
    }

    // ── Prompt card ───────────────────────────────────────────────────────────
    constexpr float fieldH    = 82.f;
    constexpr float fieldH_sm = 56.f;
    {
        // Build the chip list first so the card height can account for it.
        struct Chip { std::string label; sf::Color border; sf::Color text; };
        std::vector<Chip> chips;
        if (currentDsl.subject) {
            const auto& subj = *currentDsl.subject;
            const std::string lbl = subj.value + prompt_chips::weightLabel(subj.weight);
            chips.push_back({lbl, colors.gold, colors.goldLt});
        }
        for (const auto& tok : currentDsl.positive) {
            const std::string lbl = tok.value + prompt_chips::weightLabel(tok.weight);
            const sf::Color border = (tok.weight > 1.f) ? colors.blueLt
                                   : (tok.weight < 1.f) ? colors.muted : colors.border;
            chips.push_back({lbl, border, colors.text});
        }

        constexpr float chipH = 20.f, chipStep = 22.f, chipPadX = 6.f, chipGap = 4.f;
        sf::Text measure; measure.setFont(font); measure.setCharacterSize(11);
        int chipRows = 0;
        if (!chips.empty()) {
            chipRows = 1;
            float cxp = cinX;
            for (const auto& c : chips) {
                // As UTF-8, as the label is drawn: read byte by byte, the sign of
                // a weight counted as two characters and its box was too wide.
                measure.setString(sf::String::fromUtf8(c.label.begin(), c.label.end()));
                const float cw = measure.getLocalBounds().width + chipPadX * 2.f;
                if (cxp + cw > cinX + cinW && cxp > cinX) {
                    if (++chipRows > 2) { chipRows = 2; break; }
                    cxp = cinX;
                }
                cxp += cw + chipGap;
            }
        }

        // One chip row and, on SD 1.5, the compiled line are reserved even while
        // they are empty: the Negative field and the cards below must not move when
        // the first text is typed. Only a second chip row still shifts them.
        // +6: breathing room between the last chip row and the "Negative" label.
        const int   reservedRows   = std::max(chipRows, 1);
        const float chipsBlockH    = 6.f + static_cast<float>(reservedRows) * chipStep + 6.f;
        const bool  hasCompiled    = !compiledPreview.empty();
        const bool  reserveCompiled = hasCompiled || currentModelType() == ModelType::SD15;
        // Blocks: one two-line field per block in place of the Positive field
        // and its chips (the fields are the structure the chips showed).
        constexpr float blockFieldH = 46.f, blockStep = 16.f + blockFieldH + 6.f;
        const float positiveH = blocksMode()
            ? static_cast<float>(prompt_blocks::kCount) * blockStep
            : 16.f + fieldH + chipsBlockH;
        const float contentH = positiveH + 16.f + fieldH_sm + (reserveCompiled ? 18.f : 0.f);
        const float cardH    = 32.f + contentH + 10.f;

        const float top   = y;
        const float inner = drawCard(top, cardH, "PROMPT");

        // Header: the token count next to the title, the form switch on the right.
        if (promptTokens >= 0) {
            // One chunk: the count against the 75 it holds. More: the chunks.
            // Red only when the end of the prompt is not read at all. How many
            // tokens are lost is not shown: chunks end at commas, so it is not
            // the count minus 225, and the figure read as a mistake (QA pass 14).
            const bool over = promptDropped > 0;
            const std::string n = std::to_string(promptTokens);
            const std::string label =
                  over             ? n + " tokens: the end of the prompt is not read"
                : promptChunks > 1 ? n + " tokens, " + std::to_string(promptChunks) + " chunks"
                                   : n + " / " + std::to_string(kPromptTokenLimit) + " tokens";
            drawText(win, font, label, over ? colors.red : colors.muted, cinX + 58.f, top + 11.f, 10);
        }
        constexpr float formW = 56.f, formH = 18.f;
        btnPromptBlocks_  = {cinX + cinW - formW,              top + 7.f, formW, formH};
        btnPromptClassic_ = {cinX + cinW - formW * 2.f - 4.f,  top + 7.f, formW, formH};
        drawButton(win, btnPromptClassic_, "Classic", colors.surfaceInset,
                   blocksMode() ? colors.text : colors.goldLt, false, 10, font);
        drawButton(win, btnPromptBlocks_,  "Blocks",  colors.surfaceInset,
                   blocksMode() ? colors.goldLt : colors.text, false, 10, font);

        float iy = inner;
        if (blocksMode()) {
            // A hidden field keeps no rect: clicks and the wheel cannot reach it.
            positiveArea.setRect({});
            for (std::size_t b = 0; b < blockAreas.size(); ++b) {
                drawText(win, font, prompt_blocks::kLabels[b], colors.muted, cinX, iy, 11);
                iy += 16.f;
                blockAreas[b].setRect({cinX, iy, cinW, blockFieldH});
                blockAreas[b].render(win, font);
                iy += blockFieldH + 6.f;
            }
        } else {
            for (auto& a : blockAreas) a.setRect({});
            drawText(win, font, "Positive", colors.muted, cinX, iy, 11);
            iy += 16.f;
            positiveArea.setRect({cinX, iy, cinW, fieldH});
            positiveArea.render(win, font);
            iy += fieldH;
        }

        // Compiled positive (SD 1.5): directly under the field it belongs to.
        if (hasCompiled) {
            measure.setCharacterSize(10);
            std::string txt = compiledPreview;
            measure.setString(txt);
            while (!txt.empty() && measure.getLocalBounds().width > cinW - 14.f) {
                txt.pop_back(); measure.setString(txt);
            }
            if (txt.size() < compiledPreview.size()) txt += "\xe2\x80\xa6";
            drawText(win, font, "\xe2\x86\x92 " + txt, colors.muted, cinX, iy + 2.f, 10);
        }
        if (reserveCompiled) iy += 18.f;

        if (!blocksMode() && chipRows > 0) {
            float cx = cinX, cy = iy + 6.f; int rows = 1;
            // The size of the labels again: the compiled line above set the
            // measuring text to its own, smaller one, and each box came out a
            // tenth narrower than its label (QA pass 14, B3; seen again in the
            // captures of pass 21).
            measure.setCharacterSize(11);
            for (const auto& chip : chips) {
                measure.setString(sf::String::fromUtf8(chip.label.begin(), chip.label.end()));
                const float cw = measure.getLocalBounds().width + chipPadX * 2.f;
                if (cx + cw > cinX + cinW && cx > cinX) {
                    cy += chipStep; cx = cinX;
                    if (++rows > 2) break;
                }
                drawRect(win, {cx, cy, cw, chipH}, colors.panel, chip.border, 1.f);
                drawText(win, font, chip.label, chip.text, cx + chipPadX, cy + 4.f, 11);
                cx += cw + chipGap;
            }
        }
        if (!blocksMode()) iy += chipsBlockH;

        drawText(win, font, "Negative", colors.muted, cinX, iy, 11);
        iy += 16.f;
        negativeArea.setRect({cinX, iy, cinW, fieldH_sm});
        negativeArea.setTextColor(colors.muted);
        negativeArea.render(win, font);
        iy += fieldH_sm;

        y = top + cardH + cardGap;
    }

    // ── Regions card (a prompt per part of the image) ─────────────────────────
    {
        const int parts = region::partCount(regionLayout);
        constexpr float regionFieldH = 46.f, regionStep = 16.f + regionFieldH + 6.f;
        constexpr float layoutH = 26.f, diagramH = 52.f;
        const float cardH = regionsOn
            ? 32.f + 24.f + 8.f + layoutH + 10.f + diagramH + 10.f
              + static_cast<float>(parts) * regionStep + 16.f + 8.f
            : 32.f + 24.f + 8.f;
        const float top   = y;
        const float inner = drawCard(top, cardH, "REGIONS");

        // Whole row is the hit target; switch pill sits on the left.
        btnRegionsToggle_ = {cinX, inner, cinW, 22.f};
        drawSwitch({cinX, inner, 38.f, 21.f}, regionsOn, true);
        drawText(win, font, "A text for each part of the image", colors.text, cinX + 48.f, inner + 4.f, 12);

        // A field that is not shown keeps no rect: clicks and the wheel cannot reach it.
        for (auto& a : regionAreas) a.setRect({});
        btnRegionLayout_ = {};

        if (regionsOn) {
            // Header: the token count of the longest region text with the
            // prompt after it, as the PROMPT card shows its own.
            if (regionTokens >= 0) {
                const bool over = regionDropped > 0;
                const std::string n = std::to_string(regionTokens);
                const std::string label =
                      over             ? n + " tokens: the end of the text is not read"
                    : regionChunks > 1 ? n + " tokens, " + std::to_string(regionChunks) + " chunks"
                                       : n + " / " + std::to_string(kPromptTokenLimit) + " tokens with the prompt";
                drawText(win, font, label, over ? colors.red : colors.muted, cinX + 66.f, top + 11.f, 10);
            }

            float ry = inner + 24.f + 8.f;

            // The layouts, the one in use lit.
            const float bw = (cinW - 4.f * static_cast<float>(region::kLayouts.size() - 1))
                           / static_cast<float>(region::kLayouts.size());
            for (std::size_t i = 0; i < region::kLayouts.size(); ++i) {
                btnRegionLayout_[i] = {cinX + static_cast<float>(i) * (bw + 4.f), ry, bw, layoutH};
                drawButton(win, btnRegionLayout_[i], region::layoutLabel(region::kLayouts[i]), colors.surfaceInset,
                           region::kLayouts[i] == regionLayout ? colors.goldLt : colors.text, false, 11, font);
            }
            ry += layoutH + 10.f;

            // The image in small, cut as the layout cuts it: a part with a text
            // is lit, an empty one is left to the prompt alone.
            const region::Card card = regionCard();
            const imagesize::Size size = runSize();
            const float aspect = size.w > 0 && size.h > 0
                ? static_cast<float>(size.w) / static_cast<float>(size.h) : 1.f;
            const float dw = std::clamp(diagramH * aspect, 40.f, 130.f);
            int filled = 0;
            for (int part = 0; part < parts; ++part) {
                const bool has = !region::fromCard({regionLayout, {card.texts[static_cast<std::size_t>(part)]}}).empty();
                if (has) ++filled;
                const float a = static_cast<float>(part) / static_cast<float>(parts);
                const float b = static_cast<float>(part + 1) / static_cast<float>(parts);
                const sf::FloatRect box = regionLayout == region::Layout::Rows2
                    ? sf::FloatRect{cinX, ry + a * diagramH, dw, (b - a) * diagramH}
                    : sf::FloatRect{cinX + a * dw, ry, (b - a) * dw, diagramH};
                drawRect(win, box, has ? colors.panel : colors.surfaceInset,
                         has ? colors.borderHi : colors.border, 1.f);
                // The first letter of the part's name: a narrow image has no room for more.
                drawText(win, font, std::string(1, region::partLabel(regionLayout, part)[0]),
                         has ? colors.goldLt : colors.muted, box.left + 4.f, box.top + 3.f, 10);
            }
            // What a step costs: the negative prompt's pass (none at CFG 1), one
            // per text, one for the prompt alone when a part is empty.
            const bool uncond = !(generationParams.guidanceScale == 1.0f
                                  && (generationParams.negativeGuidanceScale <= 0.0f
                                      || generationParams.negativeGuidanceScale == 1.0f));
            const int  plain  = 1 + (uncond ? 1 : 0);
            const int  passes = filled + (filled < parts ? 1 : 0) + (uncond ? 1 : 0);
            const float tx = cinX + dw + 12.f;
            drawText(win, font,
                     filled == 0 ? std::string("No text yet: a run without regions")
                                 : std::to_string(passes) + " passes per step instead of " + std::to_string(plain),
                     colors.text, tx, ry + 8.f, 11);
            drawText(win, font, "An empty field: the prompt alone there", colors.muted, tx, ry + 28.f, 10);
            ry += diagramH + 10.f;

            for (int part = 0; part < parts; ++part) {
                MultiLineTextArea& area = regionAreas[static_cast<std::size_t>(part)];
                drawText(win, font, region::partLabel(regionLayout, part), colors.muted, cinX, ry, 11);
                ry += 16.f;
                area.setRect({cinX, ry, cinW, regionFieldH});
                area.render(win, font);
                ry += regionFieldH + 6.f;
            }
            drawText(win, font, "The prompt above is added after each text", colors.muted, cinX, ry, 10);
        }

        y = top + cardH + cardGap;
    }

    const float sliderH = 16.f;

    btnStrengthSubtle_ = {};
    btnStrengthMedium_ = {};
    btnStrengthStrong_ = {};

    // ── Editing source card (img2img — shown only with an input image) ────────
    if (!generationParams.initImagePath.empty()) {
        const bool hasVae = currentModelVaeEncoderAvailable();
        // With a VAE encoder: strength, then the mask tools (one row of buttons,
        // and with the brush on its size slider and a line of help), then a note
        // when hires is on (it is not applied to an Edit).
        const bool  extendRow  = hasVae && extendAvailable();
        const bool  extending  = extendRow && generationParams.extend.any();
        const bool  maskHiresNote = hasVae && generationParams.hires.enabled;
        // With the brush on, something painted or a side to extend: what the
        // painted area (and the added part) starts from.
        const bool  maskFillRow = hasVae && (maskToolOn || maskPainted || extending);
        const bool  fillColourRow = maskFillRow && generationParams.maskFill == MaskFill::Colour;
        // Random pixels are only drawn over at a high strength: below it they
        // stay in the result as grain, or as they are (QA pass 16, F1, B6).
        const bool  noiseNote = maskFillRow && generationParams.maskFill == MaskFill::Noise
                                && generationParams.strength < inpaint::kNoiseFillMinStrength;
        const float maskRowsH = 32.f + (maskToolOn ? 34.f + 18.f : 0.f)
                              + (maskFillRow ? 16.f + 32.f + 32.f + 34.f : 0.f) + (fillColourRow ? 34.f : 0.f)
                              + (noiseNote ? 18.f : 0.f)
                              + (maskPainted ? 16.f + 34.f : 0.f)
                              + (extendRow ? 16.f + 32.f + (extending ? 34.f + 16.f + 18.f : 0.f) : 0.f)
                              + (maskHiresNote ? 18.f : 0.f);
        const float cardH = hasVae ? 32.f + 28.f + 34.f + 10.f + maskRowsH : 32.f + 22.f + 10.f;
        const float top   = y;
        const float inner = drawCard(top, cardH, "EDITING SOURCE");

        const std::string stem =
            std::filesystem::path(generationParams.initImagePath).filename().string();
        const std::string truncated = stem.size() > 20 ? stem.substr(0, 18) + "\xe2\x80\xa6" : stem;
        btnClearInit_ = {cardX + cardW - 30.f, top + 9.f, 20.f, 18.f};
        drawButton(win, btnClearInit_, "\xc3\x97", colors.panel, colors.muted, false, 12, font);
        drawTextR(win, font, truncated, colors.blueLt, btnClearInit_.left - 8.f, top + 11.f, 10);

        if (hasVae) {
            const sf::Color subtleCol = generationParams.strength <= 0.35f ? colors.goldLt : colors.text;
            const sf::Color mediumCol = (generationParams.strength > 0.35f && generationParams.strength < 0.7f)
                ? colors.goldLt : colors.text;
            const sf::Color strongCol = generationParams.strength >= 0.7f ? colors.goldLt : colors.text;
            const float segW = (cinW - 16.f) / 3.f;
            btnStrengthSubtle_ = {cinX,                       inner, segW, 24.f};
            btnStrengthMedium_ = {cinX + segW + 8.f,          inner, segW, 24.f};
            btnStrengthStrong_ = {cinX + (segW + 8.f) * 2.f,  inner, segW, 24.f};
            drawButton(win, btnStrengthSubtle_, "Subtle", colors.surfaceInset, subtleCol, false, 11, font);
            drawButton(win, btnStrengthMedium_, "Medium", colors.surfaceInset, mediumCol, false, 11, font);
            drawButton(win, btnStrengthStrong_, "Strong", colors.surfaceInset, strongCol, false, 11, font);

            strengthSliderTrack_ = {cinX, inner + 28.f + 14.f, cinW, sliderH};
            const float strengthNorm = (generationParams.strength - 0.05f) / 0.95f;
            char strBuf[8]; std::snprintf(strBuf, sizeof(strBuf), "%.2f", generationParams.strength);
            drawSlider(win, font, strengthSliderTrack_, std::clamp(strengthNorm, 0.f, 1.f), "Strength", strBuf);

            // Mask tools: paint the area to regenerate on the source image.
            float my = inner + 28.f + 34.f + 6.f;
            const float half = (cinW - 8.f) / 2.f;
            btnMaskTool_  = {cinX, my, half, 24.f};
            btnMaskClear_ = {cinX + half + 8.f, my, half, 24.f};
            drawButton(win, btnMaskTool_, "Paint mask", colors.surfaceInset,
                       maskToolOn ? colors.goldLt : colors.text, false, 11, font);
            drawButton(win, btnMaskClear_, "Clear mask", colors.surfaceInset,
                       maskPainted ? colors.text : colors.muted, false, 11, font);
            my += 32.f;
            if (maskToolOn) {
                maskBrushSliderTrack_ = {cinX, my + 14.f, cinW, sliderH};
                const float brushNorm = (maskBrush - kMaskBrushMin) / (kMaskBrushMax - kMaskBrushMin);
                char brushBuf[16];
                std::snprintf(brushBuf, sizeof(brushBuf), "%d %%",
                              static_cast<int>(std::lround(maskBrush * 200.f)));
                drawSlider(win, font, maskBrushSliderTrack_, std::clamp(brushNorm, 0.f, 1.f), "Brush", brushBuf);
                my += 34.f;
                drawText(win, font, fitText(font, maskSourceShown
                                                ? "Left drag paints, right drag erases"
                                                : "Select the source image to paint",
                                            cinW, 10),
                         colors.muted, cinX, my, 10);
                my += 18.f;
            } else {
                maskBrushSliderTrack_ = {};
            }
            // Outpainting: the image extended on the sides chosen, the added
            // part drawn by the run.
            if (extendRow) {
                drawText(win, font, fitText(font, "Extend the image", cinW, 10), colors.muted, cinX, my, 10);
                my += 16.f;
                const outpaint::Sides& ext = generationParams.extend;
                const int   sides[4]  = {ext.left, ext.top, ext.right, ext.bottom};
                const char* names[4]  = {"Left", "Top", "Right", "Bottom"};
                const float quarter   = (cinW - 24.f) / 4.f;
                for (std::size_t i = 0; i < 4; ++i) {
                    btnExtend_[i] = {cinX + static_cast<float>(i) * (quarter + 8.f), my, quarter, 24.f};
                    drawButton(win, btnExtend_[i], names[i], colors.surfaceInset,
                               sides[i] > 0 ? colors.goldLt : colors.text, false, 11, font);
                }
                my += 32.f;
                if (extending) {
                    extendSliderTrack_ = {cinX, my + 14.f, cinW, sliderH};
                    drawSlider(win, font, extendSliderTrack_,
                               static_cast<float>(extendAmount - kExtendMin)
                                   / static_cast<float>(kExtendMax - kExtendMin),
                               "Added on each side", std::to_string(extendAmount) + " px");
                    my += 34.f;
                    // The size the run will have; less than asked when the
                    // family's limits are reached.
                    const outpaint::Plan plan = outpaint::plan(editSourceSize.w, editSourceSize.h, ext,
                                                               currentModelType());
                    const auto sizeText = [](imagesize::Size s) {
                        return std::to_string(s.w) + " \xc3\x97 " + std::to_string(s.h);
                    };
                    const std::string line = !plan.added.any()
                        ? sizeText(plan.base) + ": as large as this model takes"
                        : sizeText(plan.base) + " \xe2\x86\x92 " + sizeText(plan.canvas)
                              + (plan.differsFrom(ext) ? " (the most this model takes)" : "");
                    drawText(win, font, fitText(font, line, cinW, 10), colors.text, cinX, my, 10);
                    my += 16.f;
                    drawText(win, font, fitText(font, "The prompt says what goes in the added part", cinW, 10),
                             colors.muted, cinX, my, 10);
                    my += 18.f;
                } else {
                    extendSliderTrack_ = {};
                }
            } else {
                btnExtend_.fill({});
                extendSliderTrack_ = {};
            }
            if (maskFillRow) {
                // What there is to fill: with a side chosen and nothing painted
                // (the tool may still be on, after Clear mask), the added part.
                drawText(win, font, fitText(font, extending && !maskPainted ? "The added part starts from"
                                                                            : "The painted area starts from",
                                            cinW, 10),
                         colors.muted, cinX, my, 10);
                my += 16.f;
                const MaskFill fill = generationParams.maskFill;
                auto lit = [&](MaskFill f) { return fill == f ? colors.goldLt : colors.text; };
                btnMaskFillOriginal_     = {cinX, my, half, 24.f};
                btnMaskFillSurroundings_ = {cinX + half + 8.f, my, half, 24.f};
                drawButton(win, btnMaskFillOriginal_, "The image", colors.surfaceInset,
                           lit(MaskFill::Original), false, 11, font);
                drawButton(win, btnMaskFillSurroundings_, "Its surroundings", colors.surfaceInset,
                           lit(MaskFill::Surroundings), false, 11, font);
                my += 32.f;
                btnMaskFillColour_ = {cinX, my, half, 24.f};
                btnMaskFillNoise_  = {cinX + half + 8.f, my, half, 24.f};
                drawButton(win, btnMaskFillColour_, "A colour", colors.surfaceInset,
                           lit(MaskFill::Colour), false, 11, font);
                drawButton(win, btnMaskFillNoise_, "Noise", colors.surfaceInset,
                           lit(MaskFill::Noise), false, 11, font);
                my += 32.f;
                if (fillColourRow) {
                    // A swatch of the colour, then its six hex digits. The
                    // field follows the colour unless it is being typed in.
                    const std::uint32_t c = generationParams.maskFillColour;
                    if (colourFieldActive != 1 && fillColourField.text() != inpaint::hexOfColour(c))
                        fillColourField.setText(inpaint::hexOfColour(c));
                    sf::RectangleShape swatch({24.f, 24.f});
                    swatch.setPosition(cinX, my + 1.f);
                    swatch.setFillColor(sf::Color(static_cast<sf::Uint8>((c >> 16) & 0xFF),
                                                  static_cast<sf::Uint8>((c >> 8) & 0xFF),
                                                  static_cast<sf::Uint8>(c & 0xFF)));
                    swatch.setOutlineThickness(1.f);
                    swatch.setOutlineColor(colors.border);
                    win.draw(swatch);
                    drawText(win, font, "#", colors.muted, cinX + 34.f, my + 5.f, 12);
                    fillColourRect_ = {cinX + 46.f, my, 76.f, 26.f};
                    fillColourField.render(win, font, fillColourRect_, colourFieldActive == 1, numericFieldStyle());
                    drawTextR(win, font, "Six hex digits", colors.muted, cinX + cinW, my + 6.f, 10);
                    my += 34.f;
                } else {
                    if (colourFieldActive == 1) cancelColourFields();
                    fillColourRect_ = {};
                }
                if (noiseNote) {
                    drawText(win, font, fitText(font, "Noise needs a strength of 0.90 or more", cinW, 10),
                             colors.goldLt, cinX, my - 4.f, 10);
                    my += 18.f;
                }
                // The soft edge around the painted area: by the size of the run
                // at the left end, then a number of pixels.
                maskFeatherSliderTrack_ = {cinX, my + 14.f, cinW, sliderH};
                const int feather = generationParams.maskFeather;
                const std::string featherText = feather < 0 ? "Auto" : std::to_string(feather) + " px";
                drawSlider(win, font, maskFeatherSliderTrack_,
                           static_cast<float>(std::min(feather, inpaint::kMaxFeather) + 1)
                               / static_cast<float>(inpaint::kMaxFeather + 1),
                           "Soft edge", featherText);
                my += 34.f;
            } else {
                btnMaskFillOriginal_ = {}; btnMaskFillSurroundings_ = {};
                btnMaskFillColour_ = {}; btnMaskFillNoise_ = {}; fillColourRect_ = {};
                if (colourFieldActive == 1) cancelColourFields();
                maskFeatherSliderTrack_ = {};
            }
            if (maskPainted) {
                // Recolour: the painted area in a new colour, without a generation.
                drawText(win, font, fitText(font, "Recolour the painted area (no generation)", cinW, 10),
                         colors.muted, cinX, my, 10);
                my += 16.f;
                if (colourFieldActive != 2 && recolourField.text() != inpaint::hexOfColour(recolourColour))
                    recolourField.setText(inpaint::hexOfColour(recolourColour));
                sf::RectangleShape swatch({24.f, 24.f});
                swatch.setPosition(cinX, my + 1.f);
                swatch.setFillColor(sf::Color(static_cast<sf::Uint8>((recolourColour >> 16) & 0xFF),
                                              static_cast<sf::Uint8>((recolourColour >> 8) & 0xFF),
                                              static_cast<sf::Uint8>(recolourColour & 0xFF)));
                swatch.setOutlineThickness(1.f);
                swatch.setOutlineColor(colors.border);
                win.draw(swatch);
                drawText(win, font, "#", colors.muted, cinX + 34.f, my + 5.f, 12);
                recolourRect_ = {cinX + 46.f, my, 76.f, 26.f};
                recolourField.render(win, font, recolourRect_, colourFieldActive == 2, numericFieldStyle());
                btnRecolour_ = {cinX + 134.f, my + 1.f, cinW - 134.f, 24.f};
                drawButton(win, btnRecolour_, "Recolour", colors.surfaceInset,
                           generateBusy ? colors.muted : colors.text, false, 11, font);
                my += 34.f;
            } else {
                if (colourFieldActive == 2) cancelColourFields();
                recolourRect_ = {}; btnRecolour_ = {};
            }
            if (maskHiresNote)
                drawText(win, font, fitText(font, "Hires fix is not applied to an Edit", cinW, 10),
                         colors.muted, cinX, my, 10);
        } else {
            btnStrengthSubtle_ = {}; btnStrengthMedium_ = {}; btnStrengthStrong_ = {};
            strengthSliderTrack_ = {};
            btnMaskTool_ = {}; btnMaskClear_ = {}; maskBrushSliderTrack_ = {};
            btnMaskFillOriginal_ = {}; btnMaskFillSurroundings_ = {};
            btnMaskFillColour_ = {}; btnMaskFillNoise_ = {}; fillColourRect_ = {};
            recolourRect_ = {}; btnRecolour_ = {};
            if (colourFieldActive != 0) cancelColourFields();
            maskFeatherSliderTrack_ = {};
            btnExtend_.fill({}); extendSliderTrack_ = {};
            drawText(win, font, "img2img not supported by this model", colors.muted, cinX, inner + 4.f, 11);
        }
        y = top + cardH + cardGap;
    } else {
        btnClearInit_        = {};
        strengthSliderTrack_ = {};
        btnMaskTool_ = {}; btnMaskClear_ = {}; maskBrushSliderTrack_ = {};
        btnMaskFillOriginal_ = {}; btnMaskFillSurroundings_ = {};
        btnMaskFillColour_ = {}; btnMaskFillNoise_ = {}; fillColourRect_ = {};
        recolourRect_ = {}; btnRecolour_ = {};
        if (colourFieldActive != 0) cancelColourFields();
        maskFeatherSliderTrack_ = {};
        btnExtend_.fill({}); extendSliderTrack_ = {};
    }

    // ── Size card ─────────────────────────────────────────────────────────────
    // Five sizes by their ratio and two fields for any other. One line of text
    // in its place in Edit (the source decides) and on a model that has one size.
    btnSize_.fill({});
    sizeWRect_ = sizeHRect_ = {};
    if (currentModel() != nullptr) {
        const ModelType       type    = currentModelType();
        const imagesize::Size size    = runSize();
        const bool            editing = !generationParams.initImagePath.empty();
        const bool            choice  = sizeChoiceAvailable() && !editing;
        const std::string     sizeStr = std::to_string(size.w) + " \xc3\x97 " + std::to_string(size.h);
        const float cardH = choice ? 32.f + 24.f + 8.f + 26.f + 10.f : 32.f + 16.f + 8.f;
        const float top   = y;
        const float inner = drawCard(top, cardH, "SIZE");
        if (!choice) {
            if (sizeFieldActive != 0) cancelSizeFields();
            drawText(win, font, fitText(font, extendOn() ? sizeStr + ", the source image extended"
                                              : editing ? sizeStr + ", from the source image"
                                                      : sizeStr + " only (re-import for other sizes)",
                                        cinW, 11),
                     colors.muted, cinX, inner + 1.f, 11);
        } else {
            static const char* const kRatio[imagesize::kNamedCount] = {"1:1", "2:3", "3:2", "9:16", "16:9"};
            const auto& sizes  = imagesize::named(type);
            // The lit ratio and the name: of the size in effect, and while a
            // field is being typed in, of what the fields would give (QA pass
            // 21, G1: `Square` beside a typed 1536 x 1024 until Enter).
            const int   picked = imagesize::namedIndex(sizeFieldActive != 0 ? typedSize() : size, type);
            const float gap    = 6.f;
            const float bw     = (cinW - gap * (imagesize::kNamedCount - 1)) / imagesize::kNamedCount;
            for (int i = 0; i < imagesize::kNamedCount; ++i) {
                btnSize_[static_cast<size_t>(i)] = {cinX + (bw + gap) * static_cast<float>(i), inner, bw, 24.f};
                drawButton(win, btnSize_[static_cast<size_t>(i)], kRatio[i], colors.surfaceInset,
                           i == picked ? colors.goldLt : colors.text, false, 11, font);
            }
            // Width x height. The fields follow the choice unless one is being typed in.
            if (sizeFieldActive == 0) {
                if (sizeWField.text() != std::to_string(size.w)) sizeWField.setText(std::to_string(size.w));
                if (sizeHField.text() != std::to_string(size.h)) sizeHField.setText(std::to_string(size.h));
            }
            const float fy = inner + 24.f + 8.f;
            const float fw = 58.f;
            sizeWRect_ = {cinX, fy, fw, 26.f};
            sizeHRect_ = {cinX + fw + 22.f, fy, fw, 26.f};
            sizeWField.render(win, font, sizeWRect_, sizeFieldActive == 1, numericFieldStyle());
            drawText(win, font, "\xc3\x97", colors.muted, cinX + fw + 7.f, fy + 5.f, 12);
            sizeHField.render(win, font, sizeHRect_, sizeFieldActive == 2, numericFieldStyle());
            drawTextR(win, font, picked >= 0 ? sizes[static_cast<size_t>(picked)].name : "Custom",
                      colors.muted, cinX + cinW, fy + 7.f, 10);
        }
        y = top + cardH + cardGap;
    }

    // ── Sampling card ─────────────────────────────────────────────────────────
    {
        const float top   = y;
        // With several images: one more row, the contact sheet.
        const float sheetRowH = generationParams.numImages > 1 ? 30.f : 0.f;
        const float inner = drawCard(top, 32.f + 30.f * 2.f + 34.f * 3.f + 8.f + sheetRowH, "SAMPLING");
        // The sampler and how its noise levels are spread: one row each, the
        // choice in use lit.
        {
            constexpr float labelW = 62.f, gap = 5.f;
            const float bx = cinX + labelW;
            const float bwS = (cinW - labelW - gap * (sd::kSamplerCount - 1)) / sd::kSamplerCount;
            drawText(win, font, "Sampler", colors.muted, cinX, inner + 5.f, 10);
            for (int i = 0; i < sd::kSamplerCount; ++i) {
                btnSampler_[static_cast<size_t>(i)] = {bx + (bwS + gap) * static_cast<float>(i), inner, bwS, 24.f};
                drawButton(win, btnSampler_[static_cast<size_t>(i)], sd::samplerName(sd::kSamplers[i]), colors.surfaceInset,
                           generationParams.sampler == sd::kSamplers[i] ? colors.goldLt : colors.text, false, 10, font);
            }
            const float ry  = inner + 30.f;
            const float bwN = (cinW - labelW - gap * (sd::kScheduleCount - 1)) / sd::kScheduleCount;
            drawText(win, font, "Schedule", colors.muted, cinX, ry + 5.f, 10);
            for (int i = 0; i < sd::kScheduleCount; ++i) {
                btnSchedule_[static_cast<size_t>(i)] = {bx + (bwN + gap) * static_cast<float>(i), ry, bwN, 24.f};
                drawButton(win, btnSchedule_[static_cast<size_t>(i)], sd::scheduleName(sd::kSchedules[i]), colors.surfaceInset,
                           generationParams.schedule == sd::kSchedules[i] ? colors.goldLt : colors.text, false, 10, font);
            }
        }
        float sy = inner + 30.f * 2.f + 14.f;

        stepsSliderTrack_ = {cinX, sy, cinW, sliderH};
        drawSlider(win, font, stepsSliderTrack_,
                   std::clamp((generationParams.numSteps - 1.f) / 49.f, 0.f, 1.f),
                   "Steps", std::to_string(generationParams.numSteps));
        sy += 34.f;

        cfgSliderTrack_ = {cinX, sy, cinW, sliderH};
        // At 1 the run makes one UNet call per step instead of two, and the
        // negative prompt is not read.
        char cfgBuf[40];
        std::snprintf(cfgBuf, sizeof(cfgBuf),
                      generationParams.guidanceScale == 1.0f && generationParams.negativeGuidanceScale <= 0.0f
                          ? "%.1f, no negative prompt" : "%.1f",
                      generationParams.guidanceScale);
        drawSlider(win, font, cfgSliderTrack_,
                   std::clamp((generationParams.guidanceScale - 1.0f) / 19.0f, 0.f, 1.f), "CFG scale", cfgBuf);
        sy += 34.f;

        imagesSliderTrack_ = {cinX, sy, cinW, sliderH};
        drawSlider(win, font, imagesSliderTrack_,
                   std::clamp((generationParams.numImages - 1.f) / 9.f, 0.f, 1.f),
                   "Images", std::to_string(generationParams.numImages));
        if (sheetRowH > 0.f) {
            // The whole row is the hit target; the pill sits on the left.
            const float ty = sy + sliderH + 10.f;
            btnContactSheet_ = {cinX, ty, cinW, 22.f};
            drawSwitch({cinX, ty, 38.f, 21.f}, generationParams.contactSheet, true);
            drawText(win, font, fitText(font, "Contact sheet: the images side by side", cinW - 48.f, 12),
                     generationParams.contactSheet ? colors.text : colors.muted, cinX + 48.f, ty + 4.f, 12);
        } else {
            btnContactSheet_ = {};
        }
        y = top + 32.f + 30.f * 2.f + 34.f * 3.f + 8.f + sheetRowH + cardGap;
    }

    // ── Hires fix card ────────────────────────────────────────────────────────
    // Gate mirrors the LoRA pattern: hiresCapable (derived from the model's graphs
    // at import) → live controls; a model lacking the flag → disabled + re-import
    // hint. The end of the scale slider depends on the family and, on SDXL, on
    // the size of the base (hiresScaleMax()).
    if (currentModel() != nullptr) {
        const bool  capable  = currentModelHiresCapable();
        const float scaleMax = hiresScaleMax();
        auto&       hires    = generationParams.hires;
        const bool  on       = capable && hires.enabled;

        // The size of the second pass, under the scale slider. Not in an Edit:
        // hires is not applied there (the Edit card says so).
        const bool  passLine = on && generationParams.initImagePath.empty();
        // Which upscaler the mode "Upscaler" runs, under the modes.
        const bool  upscalerLine = on && effectiveHiresMode() == UpscaleMode::Upscaler && !upscalerName.empty();
        const float cardH = on ? 32.f + 24.f + 8.f + 34.f + (passLine ? 16.f : 0.f) + 34.f + 30.f
                                     + (upscalerLine ? 16.f : 0.f) + 8.f
                               : 32.f + 24.f + 8.f;
        const float top   = y;
        const float inner = drawCard(top, cardH, "HIRES FIX");

        // Whole row is the hit target; switch pill sits on the left.
        btnHiresToggle_ = {cinX, inner, cinW, 22.f};
        drawSwitch({cinX, inner, 38.f, 21.f}, on, capable);
        drawText(win, font, "Upscale after denoise", capable ? colors.text : colors.muted,
                 cinX + 48.f, inner + 4.f, 12);
        if (!capable)
            drawTextR(win, font, "re-import to enable", colors.muted, cinX + cinW, inner + 5.f, 10);

        if (on) {
            float hy = inner + 24.f + 8.f + 14.f;
            const float shownScale = std::min(hires.scale, scaleMax);
            hiresScaleSliderTrack_ = {cinX, hy, cinW, sliderH};
            // Two decimals (the slider's steps of 0.05), or the three of a value
            // between two steps (a scale put back by Reuse from an image made
            // headless, such as 1.125).
            const bool wholeStep = std::abs(shownScale * 20.f - std::round(shownScale * 20.f)) < 1e-3f;
            char scBuf[16]; std::snprintf(scBuf, sizeof(scBuf), wholeStep ? "%.2f\xc3\x97" : "%.3f\xc3\x97", shownScale);
            drawSlider(win, font, hiresScaleSliderTrack_,
                       std::clamp((shownScale - 1.0f) / (scaleMax - 1.0f), 0.f, 1.f), "Hires scale", scBuf);
            hy += 34.f;

            if (passLine) {
                // The pass as the run has it (imagesize::hiresRun): SDXL's
                // ceiling, then the rule of the size. A warning where the pass
                // was measured slow on a card of this size (imagesize::hiresPassSlow).
                const ModelType type = currentModelType();
                const imagesize::Size pass = hiresNow().pass;
                const std::string size = std::to_string(pass.w) + " \xc3\x97 " + std::to_string(pass.h);
                const bool slow = imagesize::hiresPassSlow(pass, type, gpuTotalMb);
                drawText(win, font,
                         fitText(font, slow ? size + ": slow, may run out of memory" : "Second pass: " + size,
                                 cinW, 10),
                         slow ? colors.injury : colors.muted, cinX, hy - 14.f, 10);
                hy += 16.f;
            }

            hiresStrengthSliderTrack_ = {cinX, hy, cinW, sliderH};
            char hsBuf[8]; std::snprintf(hsBuf, sizeof(hsBuf), "%.2f", hires.strength);
            drawSlider(win, font, hiresStrengthSliderTrack_,
                       std::clamp((hires.strength - 0.3f) / 0.4f, 0.f, 1.f), "Hires strength", hsBuf);
            hy += 30.f;

            const bool pixelCapable = currentModelPixelHiresCapable();
            const UpscaleMode effMode = effectiveHiresMode();
            drawText(win, font, "Upscale", colors.muted, cinX, hy + 5.f, 10);
            // Three buttons share the row after the label; narrower on a narrow rail.
            const float modeW = std::clamp((cinW - 62.f - 12.f) / 3.f, 48.f, 72.f);
            btnHiresModePixel_  = {cinX + 62.f,                  hy, modeW, 22.f};
            btnHiresModeLatent_ = {cinX + 62.f + modeW + 6.f,    hy, modeW, 22.f};
            const sf::Color pixelCol  = !pixelCapable ? colors.muted
                                        : (effMode == UpscaleMode::Pixel ? colors.goldLt : colors.text);
            const sf::Color latentCol = effMode == UpscaleMode::Latent ? colors.goldLt : colors.text;
            drawButton(win, btnHiresModePixel_,  "Pixel",  colors.surfaceInset, pixelCol,  !pixelCapable, 11, font);
            drawButton(win, btnHiresModeLatent_, "Latent", colors.surfaceInset, latentCol, false, 11, font);
            // Upscaler: an upscaler model in place of the plain resize of Pixel.
            // Not drawn on a model without Pixel: the note below takes its place.
            btnHiresModeUpscaler_ = {};
            if (pixelCapable) {
                btnHiresModeUpscaler_ = {cinX + 62.f + 2.f * (modeW + 6.f), hy, modeW, 22.f};
                drawButton(win, btnHiresModeUpscaler_, "Upscaler", colors.surfaceInset,
                           !upscalerAvailable ? colors.muted
                               : (effMode == UpscaleMode::Upscaler ? colors.goldLt : colors.text),
                           !upscalerAvailable, 11, font);
            }
            if (!pixelCapable)
                drawTextR(win, font, "re-import for Pixel", colors.muted, cinX + cinW, hy + 5.f, 10);
            if (upscalerLine)
                drawText(win, font,
                         // Short: the longest of the three names left no margin with a
                         // longer hint (QA pass 33, C4); what does not fit is cut at its end.
                         fitText(font, "with " + upscalerName + " (chosen at Upscale)", cinW, 10),
                         colors.muted, cinX, hy + 28.f, 10);
        } else {
            hiresScaleSliderTrack_    = {};
            hiresStrengthSliderTrack_ = {};
            btnHiresModePixel_        = {};
            btnHiresModeLatent_       = {};
            btnHiresModeUpscaler_     = {};
        }
        y = top + cardH + cardGap;
    } else {
        btnHiresToggle_           = {};
        hiresScaleSliderTrack_    = {};
        hiresStrengthSliderTrack_ = {};
        btnHiresModePixel_        = {};
        btnHiresModeLatent_       = {};
        btnHiresModeUpscaler_     = {};
    }

    // ── ControlNet card ───────────────────────────────────────────────────────
    // The image follows a control image. Off, or nothing installed for this
    // model: one row. On: the ControlNet, the image and what is made of it.
    btnControlToggle_ = btnControlModel_ = btnControlChoose_ = btnControlUseSelected_ = {};
    btnControlClear_  = btnControlDetector_ = btnControlEdges_ = controlDetailSliderTrack_ = controlStrengthSliderTrack_ = {};
    if (currentModel() != nullptr) {
        // `controlNets` holds those of the model's family only.
        const bool installed = !controlNets.empty();
        const bool on        = installed && controlOn;
        const bool hasImage  = !controlImagePath.empty();
        const bool preview   = on && hasImage && controlPreviewSet_;
        // The preview's place, kept while one is being made (awaitControlPreview).
        const bool previewFrame = preview || (on && hasImage && controlPreviewPending_);
        const bool hiresNote = on && generationParams.hires.enabled;
        const std::string fewStepsNote = on ? controlnet::fewStepsNote(generationParams.numSteps, controlStrength)
                                            : std::string();
        const bool detectEdges = controlMethod == controlnet::ImageMethod::Canny;
        const bool detectPose  = controlMethod == controlnet::ImageMethod::Pose;
        const bool detectDepth = controlMethod == controlnet::ImageMethod::Depth;
        const auto& detectorChoices = controlDetectorChoices();
        const bool detectorRow = detectorChoices.size() > 1;
        // Where the preview would be: why there is none, or that it is coming.
        const std::string previewNote = !on ? std::string()
            : detectPose && poseDetectors.empty()   ? std::string("No pose detector installed")
            : detectDepth && depthDetectors.empty() ? std::string("No depth detector installed")
            : hasImage && !previewFrame ? controlPreviewNote : std::string();
        const float previewH = 180.f;
        const float cardH = !on ? 32.f + 24.f + 8.f
            : 32.f + 24.f + 8.f                       // switch
            + 30.f                                     // ControlNet
            + 30.f                                     // image buttons
            + 28.f                                     // detect edges
            + (detectEdges ? 34.f : 0.f)               // edge detail
            + (detectorRow ? 30.f : 0.f)               // pose or depth detector
            + (previewNote.empty() ? 0.f : 20.f)
            + (previewFrame ? previewH + 8.f : 0.f)
            + 14.f + 34.f                              // strength
            + (fewStepsNote.empty() ? 0.f : 18.f)
            + (hiresNote ? 18.f : 0.f);
        const float top   = y;
        const float inner = drawCard(top, cardH, "CONTROLNET");

        if (on && hasImage) {
            const std::string file = std::filesystem::path(controlImagePath).filename().string();
            btnControlClear_ = {cardX + cardW - 30.f, top + 9.f, 20.f, 18.f};
            drawButton(win, btnControlClear_, "\xc3\x97", colors.panel, colors.muted, false, 12, font);
            drawTextR(win, font, fitText(font, file, cinW - 150.f, 10), colors.blueLt,
                      btnControlClear_.left - 8.f, top + 11.f, 10);
        }

        btnControlToggle_ = {cinX, inner, cinW, 22.f};
        drawSwitch({cinX, inner, 38.f, 21.f}, on, installed);
        drawText(win, font, "Follow a control image", installed ? colors.text : colors.muted,
                 cinX + 48.f, inner + 4.f, 12);
        if (!installed)
            drawTextR(win, font, currentModelType() == ModelType::SDXL ? "none installed for SDXL"
                                                                       : "none installed", colors.muted,
                      cinX + cinW, inner + 5.f, 10);

        if (on) {
            float cy = inner + 24.f + 8.f;
            if (static_cast<size_t>(controlNetIdx) >= controlNets.size()) controlNetIdx = 0;

            // The ControlNet. With several installed, a click takes the next one.
            drawText(win, font, "Type", colors.muted, cinX, cy + 5.f, 10);
            btnControlModel_ = {cinX + 62.f, cy, cinW - 62.f, 22.f};
            const bool several = controlNets.size() > 1;
            const std::string label = controlNets[static_cast<size_t>(controlNetIdx)].name
                + (several ? "   (" + std::to_string(controlNetIdx + 1) + " of "
                                 + std::to_string(controlNets.size()) + ")" : "");
            drawButton(win, btnControlModel_, fitText(font, label, btnControlModel_.width - 12.f, 11),
                       colors.surfaceInset, colors.text, !several, 11, font);
            cy += 30.f;

            // The image: from a file, or the one selected in the gallery.
            const float half = (cinW - 8.f) / 2.f;
            btnControlChoose_      = {cinX, cy, half, 22.f};
            btnControlUseSelected_ = {cinX + half + 8.f, cy, half, 22.f};
            drawButton(win, btnControlChoose_, hasImage ? "Other image..." : "Choose image...",
                       colors.surfaceInset, colors.text, false, 11, font);
            drawButton(win, btnControlUseSelected_, "Use selected", colors.surfaceInset,
                       controlSelectedAvailable ? colors.text : colors.muted,
                       !controlSelectedAvailable, 11, font);
            cy += 30.f;

            // What the image is: a photo whose edges, pose or depth are found, or
            // an image that is already a control image. A click goes to the next.
            btnControlEdges_ = {cinX, cy, cinW, 22.f};
            drawButton(win, btnControlEdges_,
                       controlMethod == controlnet::ImageMethod::Canny  ? "Photo: detect its edges"
                       : detectPose  ? "Photo: detect the pose"
                       : detectDepth ? "Photo: estimate its depth"
                                     : "Already a control image",
                       colors.surfaceInset, colors.text, false, 11, font);
            cy += 28.f;

            if (detectEdges) {
                cy += 14.f;
                controlDetailSliderTrack_ = {cinX, cy, cinW, sliderH};
                char buf[16]; std::snprintf(buf, sizeof(buf), "%d%%",
                                            static_cast<int>(std::lround(controlEdgeDetail * 100.f)));
                drawSlider(win, font, controlDetailSliderTrack_,
                           std::clamp(controlEdgeDetail, 0.f, 1.f), "Edge detail", buf);
                cy += 20.f;
            }

            // The detector, when there is a choice.
            if (detectorRow) {
                std::size_t at = 0;
                for (std::size_t i = 0; i < detectorChoices.size(); ++i)
                    if (detectorChoices[i].id == controlDetector) at = i;
                drawText(win, font, "Detector", colors.muted, cinX, cy + 5.f, 10);
                btnControlDetector_ = {cinX + 62.f, cy, cinW - 62.f, 22.f};
                const std::string label = detectorChoices[at].name + "   (" + std::to_string(at + 1) + " of "
                                        + std::to_string(detectorChoices.size()) + ")";
                drawButton(win, btnControlDetector_, fitText(font, label, btnControlDetector_.width - 12.f, 11),
                           colors.surfaceInset, colors.text, false, 11, font);
                cy += 30.f;
            }

            if (!previewNote.empty()) {
                drawText(win, font, fitText(font, previewNote, cinW, 11), colors.muted, cinX, cy + 2.f, 11);
                cy += 20.f;
            }

            // What the model will follow.
            if (previewFrame) {
                sf::RectangleShape frame({cinW, previewH});
                frame.setPosition(cinX, cy);
                frame.setFillColor(colors.surfaceInset);
                win.draw(frame);
            }
            if (previewFrame && !preview) {
                // Being made: what is coming, in its place.
                if (!controlPreviewNote.empty())
                    drawText(win, font, fitText(font, controlPreviewNote, cinW - 16.f, 11), colors.muted,
                             cinX + 8.f, cy + 8.f, 11);
                cy += previewH + 8.f;
            }
            if (preview) {
                const sf::Vector2u size = controlPreviewTex_.getSize();
                const float scale = std::min(cinW / static_cast<float>(size.x),
                                             previewH / static_cast<float>(size.y));
                sf::Sprite sprite(controlPreviewTex_);
                sprite.setScale(scale, scale);
                sprite.setPosition(cinX + (cinW - size.x * scale) / 2.f,
                                   cy + (previewH - size.y * scale) / 2.f);
                win.draw(sprite);
                cy += previewH + 8.f;
            }

            cy += 14.f;
            controlStrengthSliderTrack_ = {cinX, cy, cinW, sliderH};
            char sbuf[8]; std::snprintf(sbuf, sizeof(sbuf), "%.2f", controlStrength);
            drawSlider(win, font, controlStrengthSliderTrack_,
                       std::clamp(controlStrength / kControlStrengthMax, 0.f, 1.f), "Control strength", sbuf);
            cy += 20.f;

            if (!fewStepsNote.empty()) {
                drawText(win, font, fitText(font, fewStepsNote, cinW, 10), colors.muted, cinX, cy + 2.f, 10);
                cy += 18.f;
            }
            if (hiresNote)
                drawText(win, font, fitText(font, "Hires with ControlNet can be slow at large sizes", cinW, 10),
                         colors.muted, cinX, cy + 2.f, 10);
        }
        y = top + cardH + cardGap;
    }

    // ── Seed card ─────────────────────────────────────────────────────────────
    {
        const float cardH = 32.f + 30.f + 8.f + 22.f + 10.f;
        const float top   = y;
        const float inner = drawCard(top, cardH, "SEED");

        seedField_ = {cinX, inner, cinW, 30.f};
        seedField.render(win, font, seedField_, seedInputActive, numericFieldStyle());
        if (seedField.empty() && !seedInputActive)
            drawText(win, font, "auto \xe2\x80\x94 random each run", colors.muted, cinX + 8.f, inner + 8.f, 12);

        // Lock toggle row (whole row is the hit target; pill sits on the left).
        const float ty = inner + 30.f + 8.f;
        btnSeedLock_ = {cinX, ty, cinW, 22.f};
        drawSwitch({cinX, ty, 38.f, 21.f}, seedLocked, true);
        drawText(win, font, seedLocked ? "Locked \xe2\x80\x94 reuse this seed"
                                       : "Unlocked \xe2\x80\x94 random each run",
                 seedLocked ? colors.text : colors.muted, cinX + 48.f, ty + 4.f, 12);
        y = top + cardH + cardGap;
    }

    // Body fully laid out — measure overflow, then leave the clipped body view.
    // y holds the scrolled content bottom; undo the offset for the true height.
    const float contentBottom = y + scrollY_;
    scrollMax_ = std::max(0.f, contentBottom - bodyBottom);
    win.setView(prevView);

    // ── Primary action: Generate / Edit Image (pinned, always visible) ─────────
    {
        const float genY = rect_.top + rect_.height - genH - pad;
        btnGenerate_ = {cardX, genY, cardW, genH};
        const char* label = generateCancelling ? "Cancelling..."
                          : generateBusy       ? "Generating..."
                          : generationParams.initImagePath.empty() ? "Generate"
                          : extendOn() ? "Outpaint"
                          : maskPainted ? "Inpaint" : "Edit Image";
        drawButton(win, btnGenerate_, label,
                   generateBusy ? colors.surfaceInset : colors.blue,
                   generateBusy ? colors.muted : colors.goldLt, false, 14, font);
    }

    // Scrollbar on the right edge of the body when content overflows. The thumb
    // is thin, but the whole gutter right of the cards grabs it (see handleClick).
    scrollThumb_    = {};
    scrollTrackHit_ = {};
    if (scrollMax_ > 0.f) {
        const float trackH = bodyRegion_.height;
        const float thumbH = std::max(24.f, trackH * (trackH / (trackH + scrollMax_)));
        const float t      = scrollY_ / scrollMax_;
        const float sy     = bodyRegion_.top + t * (trackH - thumbH);
        scrollThumb_    = {x + pw - 6.f, sy, 4.f, thumbH};
        scrollTrackHit_ = {x + pw - pad, bodyRegion_.top, pad, trackH};
        drawRect(win, scrollThumb_, draggingScrollbar_ ? colors.borderHi : colors.border,
                 sf::Color::Transparent, 0.f);
    } else {
        draggingScrollbar_ = false;
    }

    // ── Model dropdown list (overlay, drawn last so it renders on top) ────────
    // Overlays draw in the default view (unclipped) so a long dropdown / LoRA
    // list can extend past the body region; their anchor rects were captured in
    // screen coordinates above, so no offset is needed.
    if (showModelDropdown && !(modelSelection.list().empty() && modelSelection.unknownFamily().empty())) {
        constexpr float itemH   = 22.f;
        constexpr float listPad = 2.f;
        const float listX = btnModelDropdown_.left;
        const float listW = btnModelDropdown_.width;
        const float listY = btnModelDropdown_.top + btnModelDropdown_.height + 2.f;
        // The models that can be picked, then those of a family the app does
        // not run: greyed, with what the registry says, and no hit rect.
        const int   usable = static_cast<int>(modelSelection.list().size());
        const int   count  = usable + static_cast<int>(modelSelection.unknownFamily().size());
        // Only as many rows as fit above the window bottom; the wheel scrolls the rest.
        const float roomH   = static_cast<float>(win.getSize().y) - 8.f - listY - listPad * 2.f;
        const int   visible = std::min(count, std::max(3, static_cast<int>(roomH / itemH)));
        modelListScroll_    = std::clamp(modelListScroll_, 0, count - visible);
        const float listH = listPad * 2.f + itemH * static_cast<float>(visible);

        modelListRect_ = {listX, listY, listW, listH};
        drawRect(win, modelListRect_, colors.panel2, colors.borderHi, 1.f);
        modelDropdownItems_.assign(static_cast<size_t>(usable), sf::FloatRect{});
        if (count > visible) {
            const float trackH = listH - 4.f;
            const float thumbH = std::max(12.f, trackH * static_cast<float>(visible) / static_cast<float>(count));
            const float t      = static_cast<float>(modelListScroll_) / static_cast<float>(count - visible);
            drawRect(win, {listX + listW - 5.f, listY + 2.f + t * (trackH - thumbH), 3.f, thumbH},
                     colors.border, sf::Color::Transparent, 0.f);
        }
        for (int i = modelListScroll_; i < modelListScroll_ + visible; ++i) {
            const float itemY2 = listY + listPad + static_cast<float>(i - modelListScroll_) * itemH;
            if (i >= usable) {
                const models::UnknownFamily& unknown = modelSelection.unknownFamily()[static_cast<size_t>(i - usable)];
                const std::string why = "unknown family" + (unknown.arch.empty() ? std::string() : " (" + unknown.arch + ")");
                drawText(win, font, fitText(font, unknown.name, listW * 0.5f - 12.f, 12),
                         colors.muted, listX + 6.f, itemY2 + 4.f, 12);
                drawTextR(win, font, fitText(font, why, listW * 0.5f - 8.f, 11), colors.muted,
                          listX + listW - 8.f, itemY2 + 5.f, 11);
                continue;
            }
            modelDropdownItems_[static_cast<size_t>(i)] = {listX, itemY2, listW, itemH};
            const bool selected = (i == modelSelection.index());
            if (selected)
                drawRect(win, modelDropdownItems_[static_cast<size_t>(i)], colors.panel);
            const models::Entry& entry = modelSelection.list()[static_cast<size_t>(i)];
            drawText(win, font, fitText(font, entry.displayName, listW - 60.f, 12),
                     selected ? colors.goldLt : colors.text, listX + 6.f, itemY2 + 4.f, 12);
            const std::string badge = modelfamily::of(entry.type).name;
            drawTextR(win, font, badge, selected ? colors.goldLt : colors.muted,
                      listX + listW - 8.f, itemY2 + 5.f, 11);
        }
    } else {
        modelListRect_ = {};
        modelDropdownItems_.clear();   // no stale hit rects while the list is closed
    }

    // ── LoRA panel (overlay) ──────────────────────────────────────────────────
    if (!showLoraPanel) {
        loraPanelRect_ = {};
        loraRowToggleRects_.clear();
        loraScaleRects_.clear();
        loraWordsMarkRects_.clear();
        loraWordsOpen = -1;
    }
    if (showLoraPanel) {
        constexpr float panelW  = 340.f;
        constexpr float rowH    = 24.f;
        constexpr float scaleW  = 50.f;
        constexpr float listPad = 4.f;
        const float panelX = btnLoraPanel_.left;
        const float panelY = btnLoraPanel_.top + btnLoraPanel_.height + 2.f;
        // The rows: the LoRAs of the model's family (loraShown), by their index
        // in availableLoras. The hit rects keep that index.
        std::vector<int> shown;
        for (size_t i = 0; i < availableLoras.size(); ++i)
            if (loraShown(i)) shown.push_back(static_cast<int>(i));
        const int   count  = static_cast<int>(shown.size());

        if (count == 0) {
            // No rows: drop any hit rects left over from a previous, non-empty list
            // (a click on a stale scale rect would index the now-empty vectors).
            loraRowToggleRects_.clear();
            loraScaleRects_.clear();
            loraWordsMarkRects_.clear();
            loraWordsOpen = -1;
            activeLoraScaleIdx = -1;
            loraPanelRect_ = {panelX, panelY, panelW, 30.f};
            drawRect(win, {panelX, panelY, panelW, 30.f}, colors.panel2, colors.borderHi, 1.f);
            drawText(win, font, availableLoras.empty()
                         ? "No .safetensors found in LoRA dir"
                         : std::string("No LoRA for ") + modelfamily::of(currentModelType()).name + " in LoRA dir",
                     colors.muted, panelX + 8.f, panelY + 8.f, 11);
        } else {
            // Only as many rows as fit above the window bottom; the wheel scrolls the rest.
            const float roomH   = static_cast<float>(win.getSize().y) - 8.f - panelY - listPad * 2.f;
            const int   visible = std::min(count, std::max(3, static_cast<int>(roomH / rowH)));
            loraListScroll_     = std::clamp(loraListScroll_, 0, count - visible);
            const float panelH = listPad * 2.f + rowH * static_cast<float>(visible);
            loraPanelRect_ = {panelX, panelY, panelW, panelH};
            drawRect(win, {panelX, panelY, panelW, panelH}, colors.panel2, colors.borderHi, 1.f);

            loraRowToggleRects_.assign(availableLoras.size(), sf::FloatRect{});
            loraScaleRects_.assign(availableLoras.size(), sf::FloatRect{});
            loraWordsMarkRects_.assign(availableLoras.size(), sf::FloatRect{});
            bool wordsRowSeen = false;   // the row of the open words is among the rows drawn
            if (count > visible) {
                const float trackH = panelH - 4.f;
                const float thumbH = std::max(12.f, trackH * static_cast<float>(visible) / static_cast<float>(count));
                const float t      = static_cast<float>(loraListScroll_) / static_cast<float>(count - visible);
                drawRect(win, {panelX + panelW - 4.f, panelY + 2.f + t * (trackH - thumbH), 3.f, thumbH},
                         colors.border, sf::Color::Transparent, 0.f);
            }

            for (int row = loraListScroll_; row < loraListScroll_ + visible; ++row) {
                const int   i     = shown[static_cast<size_t>(row)];
                const float rowY2 = panelY + listPad + static_cast<float>(row - loraListScroll_) * rowH;
                const bool  sel   = (i < static_cast<int>(loraSelected.size())) && loraSelected[static_cast<size_t>(i)];

                if (sel)
                    drawRect(win, {panelX + 1.f, rowY2, panelW - 2.f, rowH}, colors.panel);

                constexpr float cbSize = 10.f;
                const float cbX = panelX + 8.f;
                const float cbY = rowY2 + (rowH - cbSize) / 2.f;
                drawRect(win, {cbX, cbY, cbSize, cbSize}, sel ? colors.goldLt : colors.panel2, colors.border, 1.f);

                const float scaleX = panelX + panelW - scaleW - 4.f;
                // The mark of a file that says its words, between the name and
                // the strength: the name gives it its room.
                constexpr float markW = 42.f;
                const bool hasWords = static_cast<size_t>(i) < loraWords.size()
                                      && !loraWords[static_cast<size_t>(i)].empty();
                const std::string name = std::filesystem::path(
                    availableLoras[static_cast<size_t>(i)]).stem().string();
                drawText(win, font,
                         fitText(font, name, panelW - scaleW - cbSize - 30.f - (hasWords ? markW + 6.f : 0.f), 11),
                         sel ? colors.goldLt : colors.text, cbX + cbSize + 6.f, rowY2 + 5.f, 11);

                loraRowToggleRects_[static_cast<size_t>(i)] = {
                    panelX, rowY2, panelW - scaleW - 4.f, rowH};
                if (hasWords) {
                    const bool          open = loraWordsOpen == i;
                    const sf::FloatRect mark{scaleX - 6.f - markW, rowY2 + 4.f, markW, rowH - 8.f};
                    drawRect(win, mark, colors.surfaceInset, open ? colors.goldLt : colors.border, 1.f);
                    drawTextC(win, font, "words", open ? colors.goldLt : colors.muted,
                              mark.left + mark.width / 2.f, mark.top + 1.f, 10);
                    loraWordsMarkRects_[static_cast<size_t>(i)] = mark;
                    if (open) {
                        wordsRowSeen     = true;
                        loraWordsAnchor_ = {panelX + panelW + 4.f, rowY2};
                    }
                }

                loraScaleRects_[static_cast<size_t>(i)] = {scaleX, rowY2 + 2.f, scaleW, rowH - 4.f};
                if (i < static_cast<int>(loraScaleFields.size()))
                    loraScaleFields[static_cast<size_t>(i)].render(
                        win, font, loraScaleRects_[static_cast<size_t>(i)],
                        activeLoraScaleIdx == i, numericFieldStyle());
            }
            // Open words whose row is no longer in the list (scrolled away,
            // another family's model chosen) are closed.
            if (!wordsRowSeen) loraWordsOpen = -1;
        }
    }

    (void)y; // suppress unused-variable warning
}

void SettingsPanel::renderLoraWords(sf::RenderWindow& win, sf::Font& font) {
    loraWordsRect_ = {};
    loraWordChipRects_.clear();
    const auto index = static_cast<size_t>(loraWordsOpen);
    if (loraWordsOpen < 0 || !showLoraPanel || index >= loraWords.size() || index >= availableLoras.size()
        || loraWords[index].empty()) {
        loraWordsOpen = -1;
        loraWordCopied_.clear();
        return;
    }
    const auto&                colors = Theme::instance().colors();
    const lora_catalog::Words& words  = loraWords[index];

    constexpr float boxW = 300.f, pad = 10.f, chipH = 22.f, chipGap = 6.f, chipPadX = 7.f, lineH = 15.f;
    const float innerW = boxW - pad * 2.f;
    // An exact word is the one typed at the training. Tags are what the
    // training images were described with: the trigger word is usually among
    // the first, the others say what the images show.
    const std::vector<std::string> note = wrapLines(
        font,
        words.declared ? (words.words.size() == 1 ? "Trigger word, as the file gives it. Click it to copy it."
                                                  : "Trigger words, as the file gives them. Click one to copy it.")
        : words.exact  ? "Trigger word, set at training. Click it to copy it."
                       :"Most used training tags (the trigger word is usually among the first). Click one to copy it.",
        innerW, 11, 3);

    // The chips, one per word, wrapped: where each goes inside the box.
    struct Chip { std::string label, count; float x, y, w; };
    sf::Text measure;
    measure.setFont(font);
    measure.setCharacterSize(11);
    const auto widthOf = [&](const std::string& s) {
        measure.setString(sf::String::fromUtf8(s.begin(), s.end()));
        return std::ceil(measure.getLocalBounds().width);
    };
    std::vector<Chip> chips;
    float chipX = 0.f, chipY = 0.f;
    for (const lora_catalog::Word& word : words.words) {
        const std::string count  = words.exact ? std::string() : std::to_string(word.count);
        const float       countW = count.empty() ? 0.f : widthOf(count) + 6.f;
        const std::string label  = fitText(font, word.text, innerW - chipPadX * 2.f - countW, 11);
        const float       w      = widthOf(label) + countW + chipPadX * 2.f;
        if (chipX > 0.f && chipX + w > innerW) {
            chipX = 0.f;
            chipY += chipH + chipGap;
        }
        chips.push_back({label, count, chipX, chipY, w});
        chipX += w + chipGap;
    }

    const float titleH = 20.f;
    const float noteH  = lineH * static_cast<float>(note.size());
    const float boxH   = pad + titleH + noteH + 6.f + chipY + chipH + 8.f + lineH + pad;
    // Right of the list at its row, kept inside the window.
    const float winW = static_cast<float>(win.getSize().x);
    const float winH = static_cast<float>(win.getSize().y);
    const float x = std::round(std::max(8.f, std::min(loraWordsAnchor_.x, winW - 8.f - boxW)));
    const float y = std::round(std::max(8.f, std::min(loraWordsAnchor_.y, winH - 8.f - boxH)));
    loraWordsRect_ = {x, y, boxW, boxH};
    drawRect(win, loraWordsRect_, colors.panel2, colors.borderHi, 1.f);

    float lineY = y + pad;
    drawText(win, font, fitText(font, std::filesystem::path(availableLoras[index]).stem().string(), innerW, 12),
             colors.goldLt, x + pad, lineY, 12);
    lineY += titleH;
    for (const std::string& line : note) {
        drawText(win, font, line, colors.muted, x + pad, lineY, 11);
        lineY += lineH;
    }
    lineY += 6.f;
    for (std::size_t k = 0; k < chips.size(); ++k) {
        const Chip&         chip = chips[k];
        const sf::FloatRect box{x + pad + chip.x, lineY + chip.y, chip.w, chipH};
        const bool          copied = !loraWordCopied_.empty() && words.words[k].text == loraWordCopied_;
        drawRect(win, box, colors.surfaceInset, copied ? colors.goldLt : colors.border, 1.f);
        drawText(win, font, chip.label, copied ? colors.goldLt : colors.text, box.left + chipPadX, box.top + 4.f, 11);
        if (!chip.count.empty())
            drawTextR(win, font, chip.count, colors.muted, box.left + box.width - chipPadX, box.top + 4.f, 11);
        loraWordChipRects_.push_back(box);
    }
    lineY += chipY + chipH + 8.f;
    if (!loraWordCopied_.empty())
        drawText(win, font, fitText(font, "Copied: " + loraWordCopied_, innerW, 11), colors.greenLt,
                 x + pad, lineY, 11);
}

// ── Event handling ────────────────────────────────────────────────────────────

bool SettingsPanel::handleClick(sf::Vector2f pos) {
    // Model dropdown (check open list first — it renders on top)
    if (btnModelDropdown_.contains(pos)) {
        showModelDropdown = !showModelDropdown;
        // Open with the current model in view (render clamps to the valid range).
        if (showModelDropdown) {
            modelListScroll_ = std::max(0, modelSelection.index() - 2);
            // One overlay at a time: the LoRA list is drawn after this menu and
            // would cover rows that take the click (QA pass 33, B4). The other
            // way round needs nothing: any click outside the open menu closes it.
            showLoraPanel      = false;
            loraWordsOpen      = -1;
            activeLoraScaleIdx = -1;
        }
        return true;
    }
    if (showModelDropdown) {
        for (int i = 0; i < static_cast<int>(modelDropdownItems_.size()); ++i) {
            if (modelDropdownItems_[static_cast<size_t>(i)].contains(pos)) {
                modelPicked       = i;   // selected by the controller (models::Selection)
                showModelDropdown = false;
                return true;
            }
        }
        showModelDropdown = false; // click outside closes
        return true;
    }

    // LoRA panel
    if (btnLoraPanel_.contains(pos)) {
        showLoraPanel = !showLoraPanel;
        activeLoraScaleIdx = -1;
        return true;
    }
    if (showLoraPanel) {
        // The open words: a click on one copies it, as it is in the file (not
        // as it is cut to fit); anywhere else on them does nothing.
        if (loraWordsOpen >= 0 && loraWordsRect_.contains(pos)) {
            const auto open = static_cast<size_t>(loraWordsOpen);
            for (size_t k = 0; k < loraWordChipRects_.size(); ++k) {
                if (!loraWordChipRects_[k].contains(pos) || open >= loraWords.size()
                    || k >= loraWords[open].words.size())
                    continue;
                loraWordCopied_ = loraWords[open].words[k].text;
                sf::Clipboard::setString(sf::String::fromUtf8(loraWordCopied_.begin(), loraWordCopied_.end()));
                break;
            }
            activeLoraScaleIdx = -1;
            return true;
        }
        // The mark of a row opens its words, closes them when they are open.
        for (int i = 0; i < static_cast<int>(loraWordsMarkRects_.size()); ++i) {
            if (loraWordsMarkRects_[static_cast<size_t>(i)].contains(pos)) {
                loraWordsOpen = loraWordsOpen == i ? -1 : i;
                loraWordCopied_.clear();
                activeLoraScaleIdx = -1;
                return true;
            }
        }
        for (int i = 0; i < static_cast<int>(loraScaleRects_.size()); ++i) {
            if (loraScaleRects_[static_cast<size_t>(i)].contains(pos)) {
                activeLoraScaleIdx = i;
                seedInputActive    = false;
                if (i < static_cast<int>(loraScaleFields.size()))
                    loraScaleFields[static_cast<size_t>(i)].handleClick(pos);
                return true;
            }
        }
        for (int i = 0; i < static_cast<int>(loraRowToggleRects_.size()); ++i) {
            if (loraRowToggleRects_[static_cast<size_t>(i)].contains(pos)) {
                if (i < static_cast<int>(loraSelected.size()))
                    loraSelected[static_cast<size_t>(i)] = !loraSelected[static_cast<size_t>(i)];
                activeLoraScaleIdx = -1;
                return true;
            }
        }
        // Inside the panel but not on a row (padding): swallow, the panel covers
        // whatever is underneath. Outside: close it and let the click through.
        if (loraPanelRect_.contains(pos)) { activeLoraScaleIdx = -1; return true; }
        showLoraPanel      = false;
        loraWordsOpen      = -1;
        activeLoraScaleIdx = -1;
    }

    // Primary action button (ignored while a generation thread is alive)
    if (btnGenerate_.contains(pos)) {
        if (!generateBusy) generateRequested = true;
        return true;
    }

    // Scrollbar gutter: grab the thumb, or jump it under the cursor and grab it.
    if (scrollMax_ > 0.f && scrollTrackHit_.contains(pos)) {
        draggingScrollbar_ = true;
        scrollGrabDy_ = scrollThumb_.contains({scrollThumb_.left, pos.y})
                      ? pos.y - scrollThumb_.top
                      : scrollThumb_.height / 2.f;
        dragScrollbarTo(pos.y);
        return true;
    }

    // Everything below lives in the scrollable body. Cards scrolled out of the
    // visible body (under the pinned Generate strip) keep their screen-space hit
    // rects, so reject clicks that are not actually inside the body viewport.
    if (!bodyRegion_.contains(pos)) return true;

    // Any body click moves keyboard focus away from a LoRA scale field.
    activeLoraScaleIdx = -1;

    // Slider tracks — initiate drag. The handle is centred on the value, so at
    // an end of the track half of it lies past the track: it is part of the hit.
    const auto sliderHit = [](const sf::FloatRect& track, sf::Vector2f p) {
        if (track.width <= 0.f) return false;
        return sf::FloatRect{track.left - kSliderThumbW / 2.f, track.top - (kSliderThumbH - track.height) / 2.f,
                             track.width + kSliderThumbW, std::max(track.height, kSliderThumbH)}.contains(p);
    };
    if (sliderHit(stepsSliderTrack_, pos))    { draggingSlider_ = DraggingSlider::Steps;    applyDraggedSlider(pos.x); return true; }
    if (sliderHit(cfgSliderTrack_, pos))      { draggingSlider_ = DraggingSlider::Cfg;      applyDraggedSlider(pos.x); return true; }
    if (sliderHit(imagesSliderTrack_, pos))   { draggingSlider_ = DraggingSlider::Images;   applyDraggedSlider(pos.x); return true; }
    if (sliderHit(strengthSliderTrack_, pos)) { draggingSlider_ = DraggingSlider::Strength; applyDraggedSlider(pos.x); return true; }
    if (sliderHit(maskBrushSliderTrack_, pos)) { draggingSlider_ = DraggingSlider::MaskBrush; applyDraggedSlider(pos.x); return true; }
    if (sliderHit(extendSliderTrack_, pos)) { draggingSlider_ = DraggingSlider::Extend; applyDraggedSlider(pos.x); return true; }
    if (sliderHit(maskFeatherSliderTrack_, pos)) { draggingSlider_ = DraggingSlider::MaskFeather; applyDraggedSlider(pos.x); return true; }
    if (sliderHit(hiresScaleSliderTrack_, pos))    { draggingSlider_ = DraggingSlider::HiresScale;    applyDraggedSlider(pos.x); return true; }
    if (sliderHit(hiresStrengthSliderTrack_, pos)) { draggingSlider_ = DraggingSlider::HiresStrength; applyDraggedSlider(pos.x); return true; }
    if (sliderHit(controlDetailSliderTrack_, pos))   { draggingSlider_ = DraggingSlider::ControlDetail;   applyDraggedSlider(pos.x); return true; }
    if (sliderHit(controlStrengthSliderTrack_, pos)) { draggingSlider_ = DraggingSlider::ControlStrength; applyDraggedSlider(pos.x); return true; }

    // ControlNet card. The switch is live only with a ControlNet installed for
    // this model (the hit rects are empty otherwise, except the switch row).
    if (btnControlClear_.contains(pos))       { controlImagePath.clear(); clearControlPreview(); return true; }
    if (btnControlToggle_.contains(pos)) {
        if (!controlNets.empty()) controlOn = !controlOn;
        return true;
    }
    if (btnControlModel_.contains(pos)) {
        if (controlNets.size() > 1) {
            controlNetIdx = (controlNetIdx + 1) % static_cast<int>(controlNets.size());
            matchControlMethodToNet();
        }
        return true;
    }
    if (btnControlDetector_.contains(pos)) {
        const auto& choices = controlDetectorChoices();
        if (choices.size() > 1) {
            std::size_t at = 0;
            for (std::size_t i = 0; i < choices.size(); ++i)
                if (choices[i].id == controlDetector) at = i;
            controlDetector = choices[(at + 1) % choices.size()].id;
        }
        return true;
    }
    if (btnControlChoose_.contains(pos))      { controlChooseRequested = true; return true; }
    if (btnControlUseSelected_.contains(pos)) {
        if (controlSelectedAvailable) controlUseSelectedRequested = true;
        return true;
    }
    if (btnControlEdges_.contains(pos)) {
        controlMethod = controlnet::nextMethod(controlReads(), controlMethod,
                                               {!poseDetectors.empty(), !depthDetectors.empty()});
        controlDetector.clear();   // the one chosen was a detector of the method left
        return true;
    }

    // Hires-fix toggle (checkbox). Only interactive when the model is hires-capable.
    if (btnHiresToggle_.contains(pos)) {
        if (currentModelHiresCapable())
            generationParams.hires.enabled = !generationParams.hires.enabled;
        return true;
    }

    // Upscale-mode toggle. Pixel is selectable only on a pixel-hires-capable model
    // (dynamic VAE encoder); Latent is always available. Consumes the click either
    // way so a disabled Pixel press is a no-op, not a fall-through.
    if (btnHiresModePixel_.contains(pos)) {
        if (currentModelPixelHiresCapable())
            generationParams.hires.mode = UpscaleMode::Pixel;
        return true;
    }
    if (btnHiresModeLatent_.contains(pos)) {
        generationParams.hires.mode = UpscaleMode::Latent;
        return true;
    }
    if (btnHiresModeUpscaler_.contains(pos)) {
        if (currentModelPixelHiresCapable() && upscalerAvailable)
            generationParams.hires.mode = UpscaleMode::Upscaler;
        return true;
    }

    // Clear init image — return to plain text-to-image
    if (btnClearInit_.contains(pos)) {
        generationParams.initImagePath.clear();
        return true;
    }
    if (btnMaskTool_.contains(pos)) {
        maskToolOn = !maskToolOn;
        // A painted area is usually to be replaced, not retouched: start high.
        if (maskToolOn && !maskPainted && generationParams.strength < 0.75f)
            generationParams.strength = 0.75f;
        return true;
    }
    for (std::size_t i = 0; i < btnExtend_.size(); ++i) {
        if (!btnExtend_[i].contains(pos)) continue;
        outpaint::Sides& ext = generationParams.extend;
        int* side[4] = {&ext.left, &ext.top, &ext.right, &ext.bottom};
        const bool first = !ext.any();
        *side[i] = *side[i] > 0 ? 0 : extendAmount;
        // An added part is drawn from nothing: start high (outpaint::kStartStrength).
        if (first && generationParams.strength < outpaint::kStartStrength)
            generationParams.strength = outpaint::kStartStrength;
        return true;
    }
    if (btnMaskClear_.contains(pos)) {
        if (maskPainted) maskClearRequested = true;
        return true;
    }
    if (btnMaskFillOriginal_.contains(pos)) {
        generationParams.maskFill = MaskFill::Original;
        return true;
    }
    if (btnMaskFillSurroundings_.contains(pos)) {
        generationParams.maskFill = MaskFill::Surroundings;
        return true;
    }
    if (btnMaskFillColour_.contains(pos)) {
        generationParams.maskFill = MaskFill::Colour;
        return true;
    }
    if (btnMaskFillNoise_.contains(pos)) {
        generationParams.maskFill = MaskFill::Noise;
        return true;
    }
    if (fillColourRect_.contains(pos)) {
        colourFieldActive = 1;
        fillColourField.handleClick(pos);
        seedInputActive = false;
        clearPromptFocus();
        return true;
    }
    if (recolourRect_.contains(pos)) {
        colourFieldActive = 2;
        recolourField.handleClick(pos);
        seedInputActive = false;
        clearPromptFocus();
        return true;
    }
    if (btnRecolour_.contains(pos)) {
        // A colour still being typed was taken when the click left its field.
        if (!generateBusy) recolourRequested = true;
        clearPromptFocus();
        return true;
    }
    if (btnStrengthSubtle_.contains(pos)) {
        generationParams.strength = 0.25f;
        return true;
    }
    if (btnStrengthMedium_.contains(pos)) {
        generationParams.strength = 0.5f;
        return true;
    }
    if (btnStrengthStrong_.contains(pos)) {
        generationParams.strength = 0.8f;
        return true;
    }

    // Prompt form: Classic | Blocks
    if (btnPromptClassic_.contains(pos)) { setBlocksMode(false); return true; }
    if (btnPromptBlocks_.contains(pos))  { setBlocksMode(true);  return true; }

    // Regions: the switch, then the layouts.
    if (btnRegionsToggle_.contains(pos)) { setRegionsOn(!regionsOn); return true; }
    for (std::size_t i = 0; i < btnRegionLayout_.size(); ++i)
        if (btnRegionLayout_[i].contains(pos)) { setRegionLayout(region::kLayouts[i]); return true; }

    // Text field focus
    for (MultiLineTextArea* area : promptAreas()) {
        if (!area->getRect().contains(pos)) continue;
        // The others lose the focus; the clicked one keeps its own state (a
        // double-click needs to know it was already active).
        for (MultiLineTextArea* other : promptAreas())
            if (other != area) other->setActive(false);
        area->handleClick(pos);
        seedInputActive = false;
        return true;
    }
    // Sampler and schedule.
    for (int i = 0; i < sd::kSamplerCount; ++i)
        if (btnSampler_[static_cast<size_t>(i)].contains(pos)) {
            generationParams.sampler = sd::kSamplers[i];
            return true;
        }
    for (int i = 0; i < sd::kScheduleCount; ++i)
        if (btnSchedule_[static_cast<size_t>(i)].contains(pos)) {
            generationParams.schedule = sd::kSchedules[i];
            return true;
        }

    // Size: a named size, or one of the two fields.
    for (int i = 0; i < imagesize::kNamedCount; ++i) {
        if (!btnSize_[static_cast<size_t>(i)].contains(pos)) continue;
        const imagesize::Size s = imagesize::named(currentModelType())[static_cast<size_t>(i)].size;
        generationParams.width  = s.w;
        generationParams.height = s.h;
        clearPromptFocus();
        return true;
    }
    if (sizeWRect_.contains(pos) || sizeHRect_.contains(pos)) {
        const bool width = sizeWRect_.contains(pos);
        sizeFieldActive = width ? 1 : 2;
        (width ? sizeWField : sizeHField).handleClick(pos);
        seedInputActive = false;
        clearPromptFocus();
        return true;
    }
    if (btnContactSheet_.contains(pos)) {
        generationParams.contactSheet = !generationParams.contactSheet;
        clearPromptFocus();
        return true;
    }
    if (btnSeedLock_.contains(pos)) {
        seedLocked = !seedLocked;
        clearPromptFocus();
        return true;
    }
    if (seedField_.contains(pos)) {
        seedInputActive = true;
        seedField.handleClick(pos);
        clearPromptFocus();
        return true;
    }

    return false;
}

void SettingsPanel::dragScrollbarTo(float mouseY) {
    const float travel = bodyRegion_.height - scrollThumb_.height;
    if (scrollMax_ <= 0.f || travel <= 0.f) return;
    const float t = std::clamp((mouseY - scrollGrabDy_ - bodyRegion_.top) / travel, 0.f, 1.f);
    scrollY_ = t * scrollMax_;
    // Same as the wheel: overlays are anchored to scrolled cards, close them.
    showModelDropdown  = false;
    showLoraPanel      = false;
    activeLoraScaleIdx = -1;
}

// The slider being dragged takes the value under the pointer. Called on the
// press too, so a click on a track moves the slider there.
void SettingsPanel::applyDraggedSlider(float mouseX) {
    if (draggingSlider_ == DraggingSlider::Steps) {
        const float t = std::clamp((mouseX - stepsSliderTrack_.left) / stepsSliderTrack_.width, 0.f, 1.f);
        generationParams.numSteps = static_cast<int>(std::round(1.f + t * 49.f));
    } else if (draggingSlider_ == DraggingSlider::Cfg) {
        const float t   = std::clamp((mouseX - cfgSliderTrack_.left) / cfgSliderTrack_.width, 0.f, 1.f);
        const float raw = 1.0f + t * 19.0f;
        // By 0.5, and by 0.1 below 3: the few-step models and LoRAs are run
        // between 1 and 2.
        generationParams.guidanceScale = raw < 3.f ? std::round(raw * 10.f) / 10.f
                                                   : std::round(raw * 2.f) / 2.f;
    } else if (draggingSlider_ == DraggingSlider::Images) {
        const float t = std::clamp((mouseX - imagesSliderTrack_.left) / imagesSliderTrack_.width, 0.f, 1.f);
        generationParams.numImages = static_cast<int>(std::round(1.f + t * 9.f));
    } else if (draggingSlider_ == DraggingSlider::Strength) {
        const float t = std::clamp((mouseX - strengthSliderTrack_.left) / strengthSliderTrack_.width, 0.f, 1.f);
        const float raw = 0.05f + t * 0.95f;
        generationParams.strength = std::round(raw / 0.05f) * 0.05f;
    } else if (draggingSlider_ == DraggingSlider::MaskBrush) {
        const float t = std::clamp((mouseX - maskBrushSliderTrack_.left) / maskBrushSliderTrack_.width, 0.f, 1.f);
        maskBrush = kMaskBrushMin + t * (kMaskBrushMax - kMaskBrushMin);
    } else if (draggingSlider_ == DraggingSlider::Extend) {
        const float t = std::clamp((mouseX - extendSliderTrack_.left) / extendSliderTrack_.width, 0.f, 1.f);
        const int   steps = (kExtendMax - kExtendMin) / imagesize::kStep;
        extendAmount = kExtendMin + static_cast<int>(std::lround(t * static_cast<float>(steps))) * imagesize::kStep;
        outpaint::Sides& ext = generationParams.extend;
        for (int* side : {&ext.left, &ext.top, &ext.right, &ext.bottom})
            if (*side > 0) *side = extendAmount;
    } else if (draggingSlider_ == DraggingSlider::MaskFeather) {
        const float t = std::clamp((mouseX - maskFeatherSliderTrack_.left) / maskFeatherSliderTrack_.width, 0.f, 1.f);
        // The left end is "Auto" (-1), then 0 to kMaxFeather pixels.
        generationParams.maskFeather =
            static_cast<int>(std::lround(t * static_cast<float>(inpaint::kMaxFeather + 1))) - 1;
    } else if (draggingSlider_ == DraggingSlider::HiresScale) {
        const float t = std::clamp((mouseX - hiresScaleSliderTrack_.left) / hiresScaleSliderTrack_.width, 0.f, 1.f);
        // Per-family end: SDXL under its ceiling (ModelFamily::hiresScaleCeiling, VRAM), SD 1.5 up to 2.0.
        // Steps of 0.05 (imagesize::kHiresScaleStep); the end of the track
        // gives the maximum itself.
        generationParams.hires.scale = imagesize::hiresSliderScale(t, hiresScaleMax());
    } else if (draggingSlider_ == DraggingSlider::HiresStrength) {
        const float t = std::clamp((mouseX - hiresStrengthSliderTrack_.left) / hiresStrengthSliderTrack_.width, 0.f, 1.f);
        const float raw = 0.3f + t * 0.4f;                 // 0.3–0.7
        generationParams.hires.strength = std::round(raw / 0.05f) * 0.05f;
    } else if (draggingSlider_ == DraggingSlider::ControlDetail) {
        const float t = std::clamp((mouseX - controlDetailSliderTrack_.left) / controlDetailSliderTrack_.width, 0.f, 1.f);
        controlEdgeDetail = std::round(t / 0.05f) * 0.05f;
    } else if (draggingSlider_ == DraggingSlider::ControlStrength) {
        const float t = std::clamp((mouseX - controlStrengthSliderTrack_.left) / controlStrengthSliderTrack_.width, 0.f, 1.f);
        controlStrength = std::round(t * kControlStrengthMax / 0.05f) * 0.05f;
    }
}

bool SettingsPanel::handleEvent(const sf::Event& e) {
    // Mouse button released — stop slider / scrollbar drag
    if (e.type == sf::Event::MouseButtonReleased && e.mouseButton.button == sf::Mouse::Left) {
        draggingSlider_    = DraggingSlider::None;
        draggingScrollbar_ = false;
        // don't consume — other panels may need release too
    }

    // Mouse moved — follow a scrollbar drag (even when the cursor leaves the rail)
    if (e.type == sf::Event::MouseMoved && draggingScrollbar_) {
        dragScrollbarTo(static_cast<float>(e.mouseMove.y));
        return true;
    }

    // Mouse moved — update dragged slider
    if (e.type == sf::Event::MouseMoved && draggingSlider_ != DraggingSlider::None) {
        applyDraggedSlider(static_cast<float>(e.mouseMove.x));
        return true;
    }

    // Mouse wheel: a prompt field captures it (to scroll its own text); anywhere
    // else over the rail body scrolls the whole rail.
    if (e.type == sf::Event::MouseWheelScrolled) {
        const sf::Vector2f pos{static_cast<float>(e.mouseWheelScroll.x),
                               static_cast<float>(e.mouseWheelScroll.y)};
        const float delta = e.mouseWheelScroll.delta > 0 ? -1.f : 1.f;
        // An open overlay list takes the wheel first (one row per notch; render
        // clamps the upper bound). It must not fall through to the rail scroll,
        // which closes the overlays.
        if (showModelDropdown && modelListRect_.contains(pos)) {
            modelListScroll_ = std::max(0, modelListScroll_ + static_cast<int>(delta));
            return true;
        }
        if (showLoraPanel && loraPanelRect_.contains(pos)) {
            loraListScroll_ = std::max(0, loraListScroll_ + static_cast<int>(delta));
            return true;
        }
        // Over the open words of a LoRA: nothing scrolls under them.
        if (loraWordsOpen >= 0 && loraWordsRect_.contains(pos)) return true;
        // Prompt fields only capture the wheel where they are actually visible
        // (their rects are screen-space and may be scrolled out of the body).
        const bool inBody = bodyRegion_.contains(pos);
        // A field with nothing to scroll lets the wheel through to the rail — the
        // two prompt fields cover most of the rail, which otherwise feels stuck.
        if (inBody)
            for (MultiLineTextArea* area : promptAreas())
                if (area->canScroll() && area->getRect().contains(pos)) { area->handleScroll(delta); return true; }
        // Anywhere else over the rail (incl. the pinned Generate strip) scrolls it.
        if (scrollMax_ > 0.f && rect_.contains(pos)) {
            scrollY_ = std::clamp(scrollY_ - e.mouseWheelScroll.delta * 48.f, 0.f, scrollMax_);
            // Overlays are anchored to scrolled cards; close them rather than let
            // them drift over the menu bar / out of the rail.
            showModelDropdown  = false;
            showLoraPanel      = false;
            activeLoraScaleIdx = -1;
            return true;
        }
    }

    // Mouse click
    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left) {
        const sf::Vector2f pos{static_cast<float>(e.mouseButton.x),
                               static_cast<float>(e.mouseButton.y)};
        const bool onOverlay = (showLoraPanel && loraPanelRect_.contains(pos))
                            || (loraWordsOpen >= 0 && loraWordsRect_.contains(pos))
                            || (showModelDropdown && modelListRect_.contains(pos));
        // A click anywhere but on the seed field takes its focus away, so an
        // emptied field shows its "auto" hint at once.
        if (!seedField_.contains(pos) || onOverlay) seedInputActive = false;
        // The same for a size field, which is read at that moment. A click on
        // the other size field keeps what was typed in this one.
        if (sizeFieldActive != 0 && (onOverlay || !(sizeWRect_.contains(pos) || sizeHRect_.contains(pos))))
            commitSizeFields();
        if (colourFieldActive != 0
            && (onOverlay || !(colourFieldActive == 1 ? fillColourRect_ : recolourRect_).contains(pos)))
            commitColourFields();
        if (!rect_.contains(pos) && !onOverlay) {
            // A click elsewhere in the window (image viewer, gallery) dismisses the
            // open overlays like a click on the rail does; it is not consumed.
            showModelDropdown  = false;
            showLoraPanel      = false;
            activeLoraScaleIdx = -1;
            return false;
        }
        return handleClick(pos);
    }

    // Keyboard / text input
    if (activeLoraScaleIdx >= 0
        && (static_cast<size_t>(activeLoraScaleIdx) >= loraScaleFields.size()
            || static_cast<size_t>(activeLoraScaleIdx) >= loraScales.size()))
        activeLoraScaleIdx = -1;   // list was repopulated under a focused field
    if (activeLoraScaleIdx >= 0) {
        const size_t idx = static_cast<size_t>(activeLoraScaleIdx);
        SingleLineTextField& field = loraScaleFields[idx];
        const bool key = e.type == sf::Event::KeyPressed;
        if (key && (e.key.code == sf::Keyboard::Escape || e.key.code == sf::Keyboard::Tab
                    || e.key.code == sf::Keyboard::Enter)) {
            activeLoraScaleIdx = -1;
            return true;
        }
        const std::string before = field.text();
        const bool used = field.handleEvent(e);
        if (field.text() != before) {
            // "" and "." are not numbers yet: 0 until a digit is there.
            try { loraScales[idx] = std::stof(field.text()); }
            catch (const std::exception&) { loraScales[idx] = 0.f; }
        }
        // Keys never fall through to the prompt fields while a strength is edited.
        return used || key || e.type == sf::Event::TextEntered;
    }

    if (colourFieldActive != 0) {
        const bool key = e.type == sf::Event::KeyPressed;
        // Escape forgets what was typed; Enter and Tab take it.
        if (key && e.key.code == sf::Keyboard::Escape) { cancelColourFields(); return true; }
        if (key && e.key.code == sf::Keyboard::Enter && !e.key.control) { commitColourFields(); return true; }
        if (key && e.key.code == sf::Keyboard::Tab) { commitColourFields(); return true; }
        // Ctrl+Enter starts a run: it is the controller's, which reads the field first.
        if (key && e.key.code == sf::Keyboard::Enter) return false;
        const bool used = (colourFieldActive == 1 ? fillColourField : recolourField).handleEvent(e);
        return used || key || e.type == sf::Event::TextEntered;
    }

    if (sizeFieldActive != 0) {
        const bool key = e.type == sf::Event::KeyPressed;
        // Escape forgets what was typed; Enter takes it; Tab goes from the
        // width to the height and takes both after the height.
        if (key && e.key.code == sf::Keyboard::Escape) { cancelSizeFields(); return true; }
        if (key && e.key.code == sf::Keyboard::Enter && !e.key.control) { commitSizeFields(); return true; }
        if (key && e.key.code == sf::Keyboard::Tab) {
            if (sizeFieldActive == 1 && !e.key.shift)      sizeFieldActive = 2;
            else if (sizeFieldActive == 2 && e.key.shift)  sizeFieldActive = 1;
            else                                           commitSizeFields();
            return true;
        }
        // Ctrl+Enter starts a run: it is the controller's, which reads the fields first.
        if (key && e.key.code == sf::Keyboard::Enter) return false;
        const bool used = (sizeFieldActive == 1 ? sizeWField : sizeHField).handleEvent(e);
        return used || key || e.type == sf::Event::TextEntered;
    }

    if (seedInputActive) {
        const bool key = e.type == sf::Event::KeyPressed;
        if (key && (e.key.code == sf::Keyboard::Escape || e.key.code == sf::Keyboard::Tab)) {
            seedInputActive = false;
            return true;
        }
        const std::string before = seedField.text();
        const bool used = seedField.handleEvent(e);
        // A seed the user edited by hand (typed, pasted, cut, undone) is one they
        // want used: lock it. Clearing the field goes back to "random each run".
        if (seedField.text() != before) seedLocked = !seedField.empty();
        return used || key || e.type == sf::Event::TextEntered;
    }

    // Tab: focus goes to the next prompt field (Shift: the previous one), and
    // from the last back to the first.
    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Tab) {
        const auto areas = promptAreas();
        const int n = static_cast<int>(areas.size());
        for (int i = 0; i < n; ++i) {
            if (!areas[static_cast<std::size_t>(i)]->isActive()) continue;
            areas[static_cast<std::size_t>(i)]->setActive(false);
            areas[static_cast<std::size_t>((i + (e.key.shift ? n - 1 : 1)) % n)]->setActive(true);
            break;
        }
        return true;
    }

    // Delegate text input to the active prompt field
    for (MultiLineTextArea* area : promptAreas())
        if (area->isActive() && area->handleEvent(e)) return true;

    return false;
}

// ── ControlNet ────────────────────────────────────────────────────────────────

void SettingsPanel::setControlPreview(const sf::Uint8* rgba, unsigned w, unsigned h) {
    controlPreviewSet_     = false;
    controlPreviewPending_ = false;
    if (!rgba || w == 0 || h == 0 || !controlPreviewTex_.create(w, h)) return;
    controlPreviewTex_.update(rgba);
    controlPreviewTex_.setSmooth(true);
    // Thin lines shown several times smaller: without this they break into dots.
    controlPreviewTex_.generateMipmap();
    controlPreviewSet_ = true;
}

void SettingsPanel::clearControlPreview() {
    controlPreviewSet_     = false;
    controlPreviewPending_ = false;
}

void SettingsPanel::awaitControlPreview() {
    controlPreviewSet_     = false;
    controlPreviewPending_ = true;
}

ControlConfig SettingsPanel::controlConfig() const {
    ControlConfig c;
    if (!controlActive()) return c;
    const ControlNetChoice& net = controlNets[static_cast<size_t>(controlNetIdx)];
    c.modelDir   = net.dir;
    c.modelName  = net.name;
    c.imagePath  = controlImagePath;
    c.image      = controlnet::imageSpec(controlCardSettings());
    c.strength   = controlStrength;
    return c;
}

void SettingsPanel::matchControlMethodToNet() {
    const controlnet::ImageMethod before = controlMethod;
    controlMethod = controlnet::methodForNet(controlReads(), controlMethod);
    if (controlMethod != before) controlDetector.clear();
}

controlnet::CardSettings SettingsPanel::controlCardSettings() const {
    controlnet::CardSettings card;
    if (static_cast<size_t>(controlNetIdx) < controlNets.size())
        card.id = controlNets[static_cast<size_t>(controlNetIdx)].id;
    card.image      = controlImagePath;
    card.method     = controlMethod;
    card.edgeDetail = controlEdgeDetail;
    card.strength   = controlStrength;
    card.detector   = controlDetector;
    return card;
}

void SettingsPanel::setControlCardSettings(const controlnet::CardSettings& given) {
    const controlnet::CardSettings card = controlnet::clamped(given);
    controlImagePath  = card.image;
    controlMethod     = card.method;
    controlEdgeDetail = card.edgeDetail;
    controlStrength   = card.strength;
    controlDetector   = card.detector;
}

