#include "TrainView.hpp"

#include <algorithm>
#include <cmath>

#include "../ui/Buttons.hpp"
#include "../ui/Helpers.hpp"
#include "../ui/Theme.h"

namespace {

constexpr float kBarH       = 40.f;
constexpr float kColumnW    = 280.f;
constexpr float kRecentRowH = 46.f;
constexpr float kPad        = 14.f;
constexpr float kBtnH       = 26.f;
constexpr float kEditorW    = 440.f;   // the caption's column, right of the image

} // namespace

void TrainView::render(sf::RenderWindow& win) {
    const auto& colors = Theme::instance().colors();
    const float winW = static_cast<float>(win.getSize().x);
    const float winH = static_cast<float>(win.getSize().y);

    win.clear(colors.bg);
    btnOpen = btnRefresh = btnAdd = btnAddFiles = btnTrain = addZone = btnPickerAdd = btnPickerCancel = {};
    btnModelPrev = btnModelNext = btnCheckpoint = btnCharacter = btnOutfit = {};
    btnCheckAgain = btnStart = btnStop = {};
    boxSheetAfter = btnSheet = btnSheetMake = btnSheetStop = btnSheetKeep = btnSheetTry = {};
    sheetCellRects.clear();
    runRowRects.assign(runRows.size(), {});
    runsRegion = {};
    runsFit    = 0;
    btnFromPrompt = btnPrevious = btnNext = btnNextWithout = btnSave = {};
    recentRects.clear();
    gridRegion = {};
    gridLayout = {};
    scrollMax  = 0.f;
    visible    = {};

    drawBar(win, winW);
    switch (mode) {
        case Mode::Dataset: drawDatasetPage(win, winW, winH); break;
        case Mode::Picker:  drawPickerPage(win, winW, winH);  break;
        case Mode::Editor:  drawEditorPage(win, winW, winH);  break;
        case Mode::Training: drawTrainingPage(win, winW, winH); break;
        case Mode::Sheet:    drawSheetPage(win, winW, winH);    break;
    }
}

void TrainView::drawBar(sf::RenderWindow& win, float winW) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    Helpers::drawRect(win, {0.f, 0.f, winW, kBarH}, colors.panel);
    Helpers::drawRect(win, {0.f, kBarH - 1.f, winW, 1.f}, colors.border);

    const float by = (kBarH - kBtnH) / 2.f;
    // Back leaves the page: to the menu from the dataset, to the training from
    // the sheet, to the dataset from the others.
    const bool toMenu = mode == Mode::Dataset;
    btnBack = {8.f, by, toMenu ? 70.f : 92.f, kBtnH};
    drawButton(win, btnBack, toMenu ? "< Back" : mode == Mode::Sheet ? "< Training" : "< Dataset", colors.panel2,
               colors.text, false, 12, font);
    const std::string title = mode == Mode::Picker ? "Train a LoRA: add images"
                            : mode == Mode::Editor ? "Train a LoRA: caption"
                            : mode == Mode::Training ? "Train a LoRA: training"
                            : mode == Mode::Sheet ? "Train a LoRA: the sheet of the epochs"
                                                   : "Train a LoRA";
    Helpers::drawText(win, font, title, colors.text, btnBack.left + btnBack.width + 14.f, by + 3.f,
                      type.subsectionTitle, true);

    float right = winW - 8.f;
    const auto place = [&](float w) {
        right -= w;
        const sf::FloatRect r{right, by, w, kBtnH};
        right -= 6.f;
        return r;
    };
    if (mode == Mode::Dataset) {
        btnRefresh = place(84.f);
        btnOpen    = place(130.f);
        btnAddFiles = place(110.f);
        btnAdd      = place(150.f);
        btnTrain   = place(96.f);
        drawButton(win, btnRefresh, "Refresh", colors.panel2, colors.text, !datasetOpen, 12, font);
        drawButton(win, btnOpen, "Open a folder...", datasetOpen ? colors.panel2 : colors.blue,
                   datasetOpen ? colors.text : colors.goldLt, false, 12, font);
        drawButton(win, btnAdd, "Add from output...", colors.panel2, colors.text, !datasetOpen, 12, font);
        drawButton(win, btnAddFiles, "Add files...", colors.panel2, colors.text, !datasetOpen, 12, font);
        drawButton(win, btnTrain, "Train...", colors.blue, colors.goldLt, !datasetOpen, 12, font);
    } else if (mode == Mode::Picker) {
        btnPickerCancel = place(84.f);
        btnPickerAdd    = place(150.f);
        drawButton(win, btnPickerCancel, "Cancel", colors.panel2, colors.text, false, 12, font);
        const std::string label = pickerTicked == 1 ? "Add 1 image"
                                : "Add " + std::to_string(pickerTicked) + " images";
        drawButton(win, btnPickerAdd, label, colors.blue, colors.goldLt, pickerTicked == 0, 12, font);
    }
}

// ── Dataset ──────────────────────────────────────────────────────────────────

void TrainView::drawDatasetPage(sf::RenderWindow& win, float winW, float winH) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    drawRecent(win, {0.f, kBarH, kColumnW, winH - kBarH});

    const float x = kColumnW + kPad;
    const float w = winW - x - kPad;
    float       y = kBarH + kPad;

    if (!message.empty())
        y += Helpers::drawWrapped(win, font, message, colors.redLt, x, y, w, type.body) + 8.f;
    if (!datasetOpen) {
        Helpers::drawText(win, font, "No dataset open", colors.text, x, y, type.pageTitle, true);
        Helpers::drawWrapped(win, font,
            "A dataset is a folder made for a training: images, and beside each a .txt file with its "
            "caption. Open a folder, or make a new one in the chooser; opening changes nothing in it.",
            colors.muted, x, y + 34.f, std::min(w, 620.f), type.body);
        return;
    }

    Helpers::drawText(win, font, Helpers::fitPath(font, folder, w, type.subsectionTitle, true),
                      colors.text, x, y, type.subsectionTitle, true);
    y += 24.f;
    Helpers::drawText(win, font, Helpers::fitText(font, counts, w, type.body),
                      countsWarn ? colors.injury : colors.muted, x, y, type.body);
    y += 20.f;
    if (!items.empty()) {
        Helpers::drawText(win, font, "Click an image for its caption. The tick takes it out of the trainings "
                          "or back in; no file is deleted.", colors.muted, x, y, type.helper);
        y += 20.f;
    } else {
        // An empty dataset: the place to click to choose files.
        y += 14.f;
        addZone = {x, y, std::min(w, 560.f), 150.f};
        Helpers::drawRect(win, addZone, colors.surfaceInset, colors.borderHi, 1.f);
        const float cx = addZone.left + addZone.width / 2.f;
        Helpers::drawTextC(win, font, dropOffered ? "Drop images here, or click to choose" : "Click to choose images",
                           colors.text, cx, addZone.top + 46.f,
                           type.subsectionTitle, true);
        Helpers::drawTextC(win, font, "Several can be given at once. A .txt of the same name given with an image",
                           colors.muted, cx, addZone.top + 80.f, type.helper);
        Helpers::drawTextC(win, font, "comes in as its caption. The files are copied; the originals stay.",
                           colors.muted, cx, addZone.top + 96.f, type.helper);
        y += addZone.height + 10.f;
    }
    drawGrid(win, {x, y, w, winH - y - kPad}, items, scroll);

    // Files held over the window: where they would go.
    if (dropHeld) {
        const sf::FloatRect page{kColumnW + 6.f, kBarH + 6.f, winW - kColumnW - 12.f, winH - kBarH - 12.f};
        sf::Color veil = colors.bg;
        veil.a = 215;
        Helpers::drawRect(win, page, veil, colors.goldLt, 2.f);
        Helpers::drawTextC(win, font, "Drop to add to this dataset", colors.goldLt, page.left + page.width / 2.f,
                           page.top + page.height / 2.f - 14.f, type.pageTitle, true);
    }
}

void TrainView::drawRecent(sf::RenderWindow& win, const sf::FloatRect& column) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    Helpers::drawRect(win, column, colors.panel);
    Helpers::drawRect(win, {column.left + column.width - 1.f, column.top, 1.f, column.height}, colors.border);

    const float x = column.left + kPad;
    const float w = column.width - 2.f * kPad;
    float       y = column.top + kPad;
    Helpers::drawText(win, font, "Datasets opened last", colors.gold, x, y, type.sectionTitle, true);
    y += 26.f;

    if (recent.empty()) {
        Helpers::drawWrapped(win, font, "None yet. \"Open a folder...\" lists it here.", colors.muted,
                             x, y, w, type.body);
        return;
    }
    for (std::size_t i = 0; i < recent.size(); ++i) {
        const sf::FloatRect row{x - 6.f, y, w + 12.f, kRecentRowH - 6.f};
        recentRects.push_back(row);
        const bool current = static_cast<int>(i) == currentRecent;
        Helpers::drawRect(win, row, current ? colors.surfaceRaised : colors.panel2,
                          current ? colors.borderHi : colors.border, 1.f);
        Helpers::drawText(win, font, Helpers::fitText(font, recent[i].name, w, type.body, true),
                          colors.text, x, y + 5.f, type.body, true);
        Helpers::drawText(win, font, Helpers::fitPath(font, recent[i].path, w, type.helper),
                          colors.muted, x, y + 22.f, type.helper);
        y += kRecentRowH;
    }
}

// ── Picker ───────────────────────────────────────────────────────────────────

void TrainView::drawPickerPage(sf::RenderWindow& win, float winW, float winH) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    const float x = kPad;
    const float w = winW - 2.f * kPad;
    float       y = kBarH + kPad;

    if (!message.empty())
        y += Helpers::drawWrapped(win, font, message, colors.redLt, x, y, w, type.body) + 8.f;
    Helpers::drawText(win, font, Helpers::fitText(font, "From the output folder: " + pickerFolder, w,
                                                  type.subsectionTitle, true),
                      colors.text, x, y, type.subsectionTitle, true);
    y += 24.f;
    const std::string hint = pickerItems.empty()
        ? "No image in the output folder."
        : "Tick the images to copy into the dataset, the newest first. The originals stay where they are; "
          "the captions are written next.";
    Helpers::drawText(win, font, Helpers::fitText(font, hint, w, type.body), colors.muted, x, y, type.body);
    y += 26.f;
    drawGrid(win, {x, y, w, winH - y - kPad}, pickerItems, pickerScroll);
}

// ── Editor ───────────────────────────────────────────────────────────────────

void TrainView::drawEditorPage(sf::RenderWindow& win, float winW, float winH) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();

    // The caption's column keeps its width; the image takes what is left.
    const float colW = std::min(kEditorW, winW * 0.5f);
    const float colX = winW - colW - kPad;
    const sf::FloatRect imageBox{kPad, kBarH + kPad, colX - 2.f * kPad, winH - kBarH - 2.f * kPad};

    Helpers::drawRect(win, imageBox, colors.surfaceInset, colors.border, 1.f);
    if (editorImage && editorImage->getSize().x > 0 && editorImage->getSize().y > 0) {
        const sf::Vector2u size = editorImage->getSize();
        const float sc = std::min({(imageBox.width - 8.f) / static_cast<float>(size.x),
                                   (imageBox.height - 8.f) / static_cast<float>(size.y), 1.f});
        sf::Sprite sprite(*editorImage);
        sprite.setScale(sc, sc);
        sprite.setPosition(imageBox.left + (imageBox.width - static_cast<float>(size.x) * sc) / 2.f,
                           imageBox.top + (imageBox.height - static_cast<float>(size.y) * sc) / 2.f);
        win.draw(sprite);
    } else {
        Helpers::drawTextC(win, font, editorImageFailed ? "This image cannot be shown" : "...", colors.muted,
                           imageBox.left + imageBox.width / 2.f, imageBox.top + imageBox.height / 2.f - 8.f,
                           type.body);
    }

    float y = kBarH + kPad;
    Helpers::drawText(win, font, Helpers::fitText(font, editorName, colW - 70.f, type.subsectionTitle, true),
                      colors.text, colX, y, type.subsectionTitle, true);
    Helpers::drawTextR(win, font, editorPosition, colors.muted, colX + colW, y + 2.f, type.body);
    y += 28.f;
    if (!message.empty())
        y += Helpers::drawWrapped(win, font, message, colors.redLt, colX, y, colW, type.body) + 8.f;

    Helpers::drawText(win, font, "Caption", colors.gold, colX, y, type.sectionTitle, true);
    y += 22.f;
    const float areaH = 9.f * 18.f + 14.f;
    captionArea.setRect({colX, y, colW, areaH});
    captionArea.render(win, font);
    y += areaH + 6.f;

    if (!tokens.empty())
        Helpers::drawText(win, font, tokens, tokensWarn ? colors.injury : colors.muted, colX, y, type.compact);
    y += 18.f;
    y += Helpers::drawWrapped(win, font,
        "What the image shows, as tags or as a sentence. The trigger word is put first by the training "
        "and counts in the tokens.", colors.muted, colX, y, colW, type.helper) + 10.f;

    btnFromPrompt = {colX, y, colW, kBtnH};
    drawButton(win, btnFromPrompt, promptOffered ? "Start from the image's prompt" : "No prompt recorded in this image",
               colors.panel2, colors.text, !promptOffered, 12, font);
    y += kBtnH + 16.f;

    const float third = (colW - 12.f) / 3.f;
    btnPrevious    = {colX, y, third, kBtnH};
    btnNext        = {colX + third + 6.f, y, third, kBtnH};
    btnNextWithout = {colX + 2.f * (third + 6.f), y, third, kBtnH};
    drawButton(win, btnPrevious, "< Previous", colors.panel2, colors.text, !hasPrevious, 12, font);
    drawButton(win, btnNext, "Next >", colors.panel2, colors.text, !hasNext, 12, font);
    drawButton(win, btnNextWithout, "Next without >", colors.panel2, colors.text, !hasNextWithout, 12, font);
    y += kBtnH + 10.f;

    btnSave = {colX, y, colW, kBtnH + 4.f};
    drawButton(win, btnSave, "Save and go back", colors.blue, colors.goldLt, false, 12, font);
    y += kBtnH + 18.f;
    Helpers::drawWrapped(win, font,
        "The caption is saved when you leave the image by one of these buttons or by \"< Dataset\". "
        "Escape leaves without saving. \"Next without\" goes to the next image without a caption.",
        colors.muted, colX, y, colW, type.helper);
}

// ── Training ─────────────────────────────────────────────────────────────────

void TrainView::drawTrainingPage(sf::RenderWindow& win, float winW, float winH) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    const SingleLineTextField::Style fieldStyle{colors.surfaceInset, colors.border, colors.borderHi,
                                                colors.text, colors.goldLt};
    const bool  locked = run == Run::Running;   // the settings of a run that is going
    const float colW   = std::min(kEditorW, winW * 0.45f);
    const float x      = kPad;
    const float labelW = 104.f;
    const float fieldH = 26.f;
    float       y      = kBarH + kPad;

    Helpers::drawText(win, font, Helpers::fitPath(font, folder, colW, type.subsectionTitle, true),
                      colors.text, x, y, type.subsectionTitle, true);
    y += 22.f;
    Helpers::drawText(win, font, usedLine, colors.muted, x, y, type.body);
    y += 30.f;

    const auto label = [&](const char* text) {
        Helpers::drawText(win, font, text, colors.muted, x, y + 6.f, type.body);
    };
    label("Name");
    nameField.render(win, font, {x + labelW, y, colW - labelW, fieldH}, activeField == Field::Name && !locked, fieldStyle);
    y += fieldH + 4.f;
    Helpers::drawText(win, font, "The LoRA's file name in the LoRA folder.", colors.muted, x + labelW, y, type.helper);
    y += 22.f;

    label("Trigger word");
    triggerField.render(win, font, {x + labelW, y, colW - labelW, fieldH}, activeField == Field::Trigger && !locked, fieldStyle);
    y += fieldH + 4.f;
    Helpers::drawText(win, font, "Put first in every caption; a prompt calls the LoRA by it.",
                      colors.muted, x + labelW, y, type.helper);
    y += 22.f;

    label("Model");
    btnModelPrev = {x + labelW, y, 28.f, fieldH};
    btnModelNext = {x + colW - 28.f, y, 28.f, fieldH};
    const sf::FloatRect modelBox{x + labelW + 32.f, y, colW - labelW - 64.f, fieldH};
    const bool several = !modelPosition.empty();
    drawButton(win, btnModelPrev, "<", colors.panel2, colors.text, locked || !several, 12, font);
    drawButton(win, btnModelNext, ">", colors.panel2, colors.text, locked || !several, 12, font);
    Helpers::drawRect(win, modelBox, colors.surfaceInset, colors.border, 1.f);
    Helpers::drawText(win, font,
                      Helpers::fitText(font, modelName.empty() ? "No SDXL model in the list" : modelName,
                                       modelBox.width - 70.f, type.body),
                      modelName.empty() ? colors.injury : colors.text, modelBox.left + 8.f, y + 6.f, type.body);
    Helpers::drawTextR(win, font, modelPosition, colors.muted, modelBox.left + modelBox.width - 8.f, y + 7.f, type.helper);
    y += fieldH + 4.f;
    // A path is cut in the middle (the file's name stays); the sentence that says there is none, at its end.
    Helpers::drawText(win, font,
                      checkpointKnown ? Helpers::fitPath(font, checkpoint, colW - labelW - 96.f, type.helper)
                                      : Helpers::fitText(font, checkpoint, colW - labelW - 96.f, type.helper),
                      checkpointKnown ? colors.muted : colors.injury, x + labelW, y + 5.f, type.helper);
    btnCheckpoint = {x + colW - 90.f, y, 90.f, 22.f};
    drawButton(win, btnCheckpoint, "Choose...", colors.panel2, colors.text, locked || modelName.empty(), 11, font);
    y += 34.f;

    label("Kind");
    const float half = (colW - labelW - 6.f) / 2.f;
    btnCharacter = {x + labelW, y, half, fieldH};
    btnOutfit    = {x + labelW + half + 6.f, y, half, fieldH};
    drawButton(win, btnCharacter, "A character", presetCharacter ? colors.blue : colors.panel2,
               presetCharacter ? colors.goldLt : colors.text, locked, 12, font);
    drawButton(win, btnOutfit, "An outfit or object", !presetCharacter ? colors.blue : colors.panel2,
               !presetCharacter ? colors.goldLt : colors.text, locked, 12, font);
    y += fieldH + 14.f;

    label("Length");
    lengthField.render(win, font, {x + labelW, y, 90.f, fieldH}, activeField == Field::Length && !locked, fieldStyle);
    Helpers::drawText(win, font, "steps", colors.muted, x + labelW + 98.f, y + 6.f, type.body);
    y += fieldH + 4.f;
    y += Helpers::drawWrapped(win, font, lengthNote, colors.muted, x + labelW, y, colW - labelW, type.helper) + 18.f;

    if (run == Run::Running) {
        btnStop = {x, y, colW, kBtnH + 6.f};
        drawButton(win, btnStop, stopArmed ? "Click again to stop the training" : "Stop", stopArmed ? colors.red : colors.panel2,
                   colors.text, false, 12, font);
    } else {
        btnStart = {x, y, colW, kBtnH + 6.f};
        const bool ready = canStart && !checksPending;
        if (replaceArmed && ready)
            drawButton(win, btnStart, "Click again to replace \"" + nameField.text() + "\"", colors.red, colors.text, false, 12, font);
        else
            drawButton(win, btnStart, checksPending ? "Checking..." : "Start the training", colors.blue, colors.goldLt,
                       !ready, 13, font);
    }
    y += kBtnH + 16.f;

    // The sheet of the epochs: a tick for after this training, and its page.
    boxSheetAfter = {x, y + 3.f, 16.f, 16.f};
    Helpers::drawRect(win, boxSheetAfter, colors.surfaceInset, locked ? colors.border : colors.borderHi, 1.f);
    if (sheetAfter)
        Helpers::drawRect(win, {boxSheetAfter.left + 4.f, boxSheetAfter.top + 4.f, 8.f, 8.f}, colors.goldLt);
    btnSheet = {x + colW - 90.f, y, 90.f, 22.f};
    drawButton(win, btnSheet, "Sheet...", colors.panel2, colors.text, locked, 11, font);
    Helpers::drawText(win, font, Helpers::fitText(font, "Then make the sheet of its files", colW - 124.f, type.body),
                      locked ? colors.muted : colors.text, x + 24.f, y + 3.f, type.body);
    y += 26.f;
    y += Helpers::drawWrapped(win, font, "One image per file the training writes, on the same prompt and seed, "
                              "side by side: to choose the file to keep. \"Sheet...\" has its prompt, and makes "
                              "it for a training already done.", colors.muted, x + 24.f, y, colW - 24.f, type.helper) + 10.f;
    if (!message.empty())
        Helpers::drawWrapped(win, font, message, colors.redLt, x, y, colW, type.body);

    // ── Right: the run when there is one, then what the checks say ───────────
    const float rx = x + colW + 2.f * kPad;
    const float rw = winW - rx - kPad;
    float       ry = kBarH + kPad;
    Helpers::drawRect(win, {rx - kPad, kBarH, 1.f, winH - kBarH}, colors.border);
    if (run != Run::None) {
        const float panelH = run == Run::Running ? winH - ry - kPad : 96.f;
        drawRunPanel(win, rx, ry, rw, panelH);
        if (run == Run::Running) return;
        ry += panelH + kPad;
    }

    Helpers::drawText(win, font, "Before the training", colors.gold, rx, ry, type.sectionTitle, true);
    btnCheckAgain = {rx + rw - 110.f, ry - 4.f, 110.f, 24.f};
    drawButton(win, btnCheckAgain, "Check again", colors.panel2, colors.text, checksPending, 11, font);
    ry += 28.f;
    if (checksPending && blockers.empty() && warnings.empty()) {
        Helpers::drawText(win, font, "Reading the images, the Python packages, the card...", colors.muted, rx, ry, type.body);
    } else {
        for (const std::string& text : blockers) {
            Helpers::drawText(win, font, "Cannot start", colors.redLt, rx, ry, type.body, true);
            ry += Helpers::drawWrapped(win, font, text, colors.redLt, rx + 96.f, ry, rw - 96.f, type.body) + 8.f;
        }
        for (const std::string& text : warnings) {
            Helpers::drawText(win, font, "To know", colors.injury, rx, ry, type.body, true);
            ry += Helpers::drawWrapped(win, font, text, colors.text, rx + 96.f, ry, rw - 96.f, type.body) + 8.f;
        }
        if (blockers.empty() && warnings.empty())
            Helpers::drawText(win, font, "Nothing to say: the training can start.", colors.greenLt, rx, ry, type.body);
        else if (blockers.empty())
            Helpers::drawText(win, font, "None of this stops the training.", colors.muted, rx, ry + 4.f, type.helper);
    }
    ry += 34.f;
    Helpers::drawRect(win, {rx, ry - 10.f, rw, 1.f}, colors.border);
    drawRuns(win, rx, ry, rw, winH - kPad);
}

// The trainings that were run, under the checks: a name, what became of it,
// what is known of it, and its buttons. A button clicked once becomes the
// question, in place of the row's buttons.
void TrainView::drawRuns(sf::RenderWindow& win, float x, float y, float w, float bottom) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    constexpr float kRowH = 64.f, kHeadH = 28.f, kNoteH = 18.f, kGap = 6.f;
    const int count = static_cast<int>(runRows.size());
    const int first = std::clamp(runsFirst, 0, std::max(0, count - 1));

    Helpers::drawText(win, font, "Trainings of this dataset", colors.gold, x, y, type.sectionTitle, true);
    if (first > 0)
        Helpers::drawTextR(win, font, std::to_string(first) + " above (the wheel)", colors.muted, x + w, y + 3.f, type.helper);
    float ry = y + kHeadH;
    runsRegion = {x, y, w, std::max(0.f, bottom - y)};
    if (runsOfDataset == 0 && first == 0) {
        Helpers::drawText(win, font, "None yet.", colors.muted, x, ry, type.body);
        ry += 26.f;
    }

    for (int i = first; i < count; ++i) {
        const bool  otherHead = i == runsOfDataset;
        const float headH     = otherHead ? kHeadH + (i > first ? 10.f : 0.f) : 0.f;   // a gap after the rows above
        const float need      = kRowH + headH + (i + 1 < count ? kNoteH : 0.f);
        if (ry + need > bottom) {
            Helpers::drawText(win, font, std::to_string(count - i) + " more below (the wheel)", colors.muted,
                              x, bottom - kNoteH + 2.f, type.helper);
            break;
        }
        if (otherHead) {
            Helpers::drawText(win, font, Helpers::fitText(font, "Other trainings in the LoRA folder (their dataset is not known)",
                                                         w, type.sectionTitle, true),
                              colors.gold, x, ry + headH - kHeadH, type.sectionTitle, true);
            ry += headH;
        }
        const RunRow& row   = runRows[static_cast<std::size_t>(i)];
        RunRowRects&  rects = runRowRects[static_cast<std::size_t>(i)];
        float right = x + w;
        if (runArmed == i && runAsk != RunAsk::None) {
            const std::string& ask = runAsk == RunAsk::Delete ? row.deleteAsk : row.filesAsk;
            const float askW = std::min(w * 0.7f, 420.f);
            rects.confirm = {right - askW, ry, askW, 22.f};
            drawButton(win, rects.confirm, Helpers::fitText(font, ask, askW - 12.f, type.helper), colors.red, colors.text,
                       false, 11, font);
            right -= askW + kGap;
        } else {
            const auto button = [&](sf::FloatRect& rect, bool shown, const char* label, float bw) {
                if (!shown) return;
                rect = {right - bw, ry, bw, 22.f};
                drawButton(win, rect, label, colors.panel2, colors.text, false, 11, font);
                right -= bw + kGap;
            };
            button(rects.del, true, "Delete", 62.f);
            button(rects.files, row.canRemoveFiles, "Remove its files", 118.f);
            button(rects.tryIt, row.canTry, "Try it", 58.f);
            button(rects.sheet, row.canSheet, "Sheet", 58.f);
        }
        Helpers::drawText(win, font, Helpers::fitText(font, row.name, std::max(40.f, right - x - 4.f), type.body, true),
                          colors.text, x, ry + 3.f, type.body, true);
        Helpers::drawText(win, font, Helpers::fitText(font, row.state, w, type.body), colors.text, x, ry + 25.f, type.body);
        Helpers::drawText(win, font, Helpers::fitText(font, row.facts, w, type.helper), colors.muted, x, ry + 44.f, type.helper);
        ry += kRowH;
        ++runsFit;
    }
}

void TrainView::drawRunPanel(sf::RenderWindow& win, float x, float y, float w, float h) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    const sf::Color headColor = run == Run::Done ? colors.greenLt : run == Run::Failed ? colors.redLt : colors.gold;
    const char* head = run == Run::Running ? "The training is running" : run == Run::Done ? "The training is done"
                     : run == Run::Failed  ? "The training failed"     : "The training was stopped";
    Helpers::drawText(win, font, head, headColor, x, y, type.sectionTitle, true);
    float ry = y + 26.f;

    if (run != Run::Running) {
        ry += Helpers::drawWrapped(win, font, runResult, colors.text, x, ry, w, type.body);
        if (!runResultLog.empty()) Helpers::drawWrapped(win, font, runResultLog, colors.muted, x, ry + 8.f, w, type.body);
        return;
    }
    Helpers::drawText(win, font, runPhase, colors.text, x, ry, type.body, true);
    if (runTotal > 0)
        Helpers::drawTextR(win, font, "step " + std::to_string(runStep) + " of " + std::to_string(runTotal),
                           colors.text, x + w, ry, type.body);
    ry += 22.f;
    Helpers::drawBar(win, x, ry, w, 10.f, runTotal > 0 ? static_cast<float>(runStep) / static_cast<float>(runTotal) : 0.f,
                     colors.gold, colors.surfaceInset);
    ry += 20.f;
    Helpers::drawText(win, font, runTime, colors.muted, x, ry, type.body);
    Helpers::drawTextR(win, font, runFiles, colors.muted, x + w, ry, type.body);
    ry += 26.f;
    Helpers::drawWrapped(win, font, "This page cannot be left while the training runs. The card is the training's: "
                         "no image can be generated until it ends.", colors.muted, x, ry, w, type.helper);
    ry += 34.f;

    // The script's last lines, the newest at the bottom.
    const sf::FloatRect logBox{x, ry, w, y + h - ry};
    if (logBox.height < 40.f) return;
    Helpers::drawRect(win, logBox, colors.surfaceInset, colors.border, 1.f);
    const float lineH = 15.f;
    const std::size_t fit = static_cast<std::size_t>((logBox.height - 12.f) / lineH);
    const std::size_t first = runLog.size() > fit ? runLog.size() - fit : 0;
    float ly = logBox.top + 6.f;
    for (std::size_t i = first; i < runLog.size(); ++i, ly += lineH)
        Helpers::drawText(win, font, Helpers::fitText(font, runLog[i], w - 16.f, type.helper), colors.muted,
                          x + 8.f, ly, type.helper);
}

// ── The sheet of the epochs ──────────────────────────────────────────────────

void TrainView::drawSheetPage(sf::RenderWindow& win, float winW, float winH) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    const SingleLineTextField::Style fieldStyle{colors.surfaceInset, colors.border, colors.borderHi,
                                                colors.text, colors.goldLt};
    const bool  locked = sheetRun == Run::Running;
    const float colW   = std::min(kEditorW, winW * 0.45f);
    const float x      = kPad;
    const float labelW = 104.f;
    const float fieldH = 26.f;
    float       y      = kBarH + kPad;

    Helpers::drawText(win, font, Helpers::fitText(font, sheetName, colW, type.subsectionTitle, true),
                      colors.text, x, y, type.subsectionTitle, true);
    y += 24.f;
    y += Helpers::drawWrapped(win, font, sheetFiles, sheetCells.size() >= 2 ? colors.muted : colors.injury, x, y, colW,
                              type.body) + 6.f;
    Helpers::drawText(win, font, Helpers::fitText(font, sheetModel, colW, type.body), colors.muted, x, y, type.body);
    y += 30.f;

    Helpers::drawText(win, font, "Prompt", colors.muted, x, y, type.body);
    y += 20.f;
    sheetPromptField.render(win, font, {x, y, colW, fieldH}, activeField == Field::SheetPrompt && !locked, fieldStyle);
    y += fieldH + 4.f;
    y += Helpers::drawWrapped(win, font, "The same for every image. Keep the trigger word in it, and leave out what "
                              "the LoRA has learnt: the sheet shows what each file does by itself.",
                              colors.muted, x, y, colW, type.helper) + 14.f;

    Helpers::drawText(win, font, "Seed", colors.muted, x, y + 6.f, type.body);
    sheetSeedField.render(win, font, {x + labelW, y, 180.f, fieldH}, activeField == Field::SheetSeed && !locked, fieldStyle);
    y += fieldH + 4.f;
    if (!sheetSeedNote.empty())
        y += Helpers::drawWrapped(win, font, sheetSeedNote, colors.muted, x, y, colW, type.helper);
    y += 10.f;

    if (!sheetShown.empty())
        y += Helpers::drawWrapped(win, font, sheetShown, colors.text, x, y, colW, type.helper) + 6.f;
    y += Helpers::drawWrapped(win, font, sheetSettings, colors.muted, x, y, colW, type.helper) + 6.f;
    if (!sheetNote.empty())
        y += Helpers::drawWrapped(win, font, sheetNote, colors.injury, x, y, colW, type.helper) + 6.f;
    y += 10.f;

    if (locked) {
        btnSheetStop = {x, y, colW, kBtnH + 6.f};
        drawButton(win, btnSheetStop, sheetStopping ? "Stopping..." : "Stop", colors.panel2, colors.text,
                   sheetStopping, 12, font);
    } else {
        // "again" as soon as there is a sheet to replace: a run of this visit,
        // or the images one made before left.
        const bool made = sheetRun != Run::None
                       || std::any_of(sheetCells.begin(), sheetCells.end(),
                                      [](const SheetCell& cell) { return !cell.path.empty(); });
        btnSheetMake = {x, y, colW, kBtnH + 6.f};
        drawButton(win, btnSheetMake, made ? "Make the sheet again" : "Make the sheet", colors.blue,
                   colors.goldLt, !sheetCanStart, 13, font);
    }
    y += kBtnH + 22.f;

    // The file the LoRA list has, another one kept in its place, the LoRA tried.
    y += Helpers::drawWrapped(win, font, sheetKeptLine, sheetCanTry ? colors.text : colors.muted, x, y, colW,
                              type.body) + 8.f;
    const float half = (colW - 6.f) / 2.f;
    btnSheetKeep = {x, y, half, kBtnH};
    btnSheetTry  = {x + half + 6.f, y, half, kBtnH};
    const bool canKeep = !locked && sheetSelected >= 0 && sheetSelected != sheetKept;
    drawButton(win, btnSheetKeep, "Keep the selected file", colors.panel2, colors.text, !canKeep, 12, font);
    drawButton(win, btnSheetTry, "Try it", colors.panel2, colors.text, locked || !sheetCanTry, 12, font);
    y += kBtnH + 6.f;
    y += Helpers::drawWrapped(win, font, "Click an image to select its file. Keeping it copies it into the LoRA "
                              "folder in place of the LoRA of that name; the training's files stay, so another "
                              "can be kept later. \"Try it\" opens the Generate screen with the LoRA ticked and "
                              "its trigger word in the prompt.", colors.muted, x, y, colW, type.helper) + 10.f;
    if (!message.empty())
        Helpers::drawWrapped(win, font, message, colors.redLt, x, y, colW, type.body);

    // ── Right: where the run is, then the images ─────────────────────────────
    const float rx = x + colW + 2.f * kPad;
    const float rw = winW - rx - kPad;
    float       ry = kBarH + kPad;
    Helpers::drawRect(win, {rx - kPad, kBarH, 1.f, winH - kBarH}, colors.border);

    if (sheetRun != Run::None) {
        const sf::Color headColor = sheetRun == Run::Done ? colors.greenLt : sheetRun == Run::Failed ? colors.redLt
                                                                                                     : colors.gold;
        const char* head = sheetRun == Run::Running ? "The sheet is being made" : sheetRun == Run::Done ? "The sheet is made"
                         : sheetRun == Run::Failed  ? "The sheet could not be made" : "The sheet was stopped";
        Helpers::drawText(win, font, head, headColor, rx, ry, type.sectionTitle, true);
        if (sheetRun == Run::Running) {
            // Before its first step an image loads the model with its file,
            // which is most of its time: said, not shown as a step that does not move.
            Helpers::drawTextR(win, font, "image " + std::to_string(std::max(1, sheetCurrent)) + " of "
                                              + std::to_string(sheetCount)
                                              + (sheetStep <= 0 ? std::string(", loading its file")
                                                 : sheetStepTotal > 0 ? ", step " + std::to_string(sheetStep) + " of "
                                                                            + std::to_string(sheetStepTotal) : ""),
                               colors.text, rx + rw, ry + 2.f, type.body);
            ry += 26.f;
            // One bar for the whole sheet: the images made, and the steps of the one being made.
            const float perImage = sheetCount > 0 ? 1.f / static_cast<float>(sheetCount) : 0.f;
            const float inImage  = sheetStepTotal > 0 ? static_cast<float>(sheetStep) / static_cast<float>(sheetStepTotal) : 0.f;
            Helpers::drawBar(win, rx, ry, rw, 10.f,
                             std::clamp((static_cast<float>(std::max(0, sheetCurrent - 1)) + inImage) * perImage, 0.f, 1.f),
                             colors.gold, colors.surfaceInset);
            ry += 20.f;
            ry += Helpers::drawWrapped(win, font, sheetStopping
                                       ? "Stopping: a file being loaded finishes first, which can take some twenty "
                                         "seconds."
                                       : "This page cannot be left while the sheet is made, and no other "
                                         "image can be generated until it ends.",
                                       sheetStopping ? colors.text : colors.muted, rx, ry, rw, type.helper) + 10.f;
        } else {
            ry += 26.f;
            ry += Helpers::drawWrapped(win, font, sheetResult, colors.text, rx, ry, rw, type.body) + 12.f;
        }
    }

    // The images, in the order the files were written: as square a grid as
    // the place allows, wider than tall (ten files: five by two).
    const std::size_t count = sheetCells.size();
    sheetCellRects.assign(count, sf::FloatRect{});
    if (count == 0) return;
    const float gap    = 10.f;
    const float labelH = 20.f;
    const float availH = winH - ry - kPad;
    if (availH < 80.f || rw < 80.f) return;
    std::size_t columns = count, rows = 1;
    float       best    = 0.f;
    for (std::size_t c = 1; c <= count; ++c) {
        const std::size_t r = (count + c - 1) / c;
        const float w = (rw - gap * static_cast<float>(c - 1)) / static_cast<float>(c);
        const float h = (availH - gap * static_cast<float>(r - 1)) / static_cast<float>(r) - labelH;
        // The images are mostly taller than wide (2:3): the cell that shows them largest.
        const float shown = std::min(w, h * 2.f / 3.f);
        if (shown > best) { best = shown; columns = c; rows = r; }
    }
    const float cellW = (rw - gap * static_cast<float>(columns - 1)) / static_cast<float>(columns);
    const float cellH = (availH - gap * static_cast<float>(rows - 1)) / static_cast<float>(rows);
    for (std::size_t i = 0; i < count; ++i) {
        const SheetCell& cell = sheetCells[i];
        const sf::FloatRect box{rx + static_cast<float>(i % columns) * (cellW + gap),
                                ry + static_cast<float>(static_cast<std::size_t>(i / columns)) * (cellH + gap),
                                cellW, cellH - labelH};
        sheetCellRects[i] = box;
        // The file the list has in green, the one clicked in the light colour.
        const bool kept     = static_cast<int>(i) == sheetKept;
        const bool selected = static_cast<int>(i) == sheetSelected;
        Helpers::drawRect(win, box, colors.surfaceInset,
                          selected ? colors.goldLt : kept ? colors.greenLt : colors.border, selected || kept ? 2.f : 1.f);
        if (cell.image) {
            const sf::Vector2u size = cell.image->getSize();
            if (size.x > 0 && size.y > 0) {
                const float scale = std::min((box.width - 2.f) / static_cast<float>(size.x),
                                             (box.height - 2.f) / static_cast<float>(size.y));
                sf::Sprite sprite(*cell.image);
                sprite.setScale(scale, scale);
                sprite.setPosition(std::round(box.left + (box.width - static_cast<float>(size.x) * scale) / 2.f),
                                   std::round(box.top + (box.height - static_cast<float>(size.y) * scale) / 2.f));
                win.draw(sprite);
            }
        } else {
            const bool making = sheetRun == Run::Running && static_cast<int>(i) + 1 == sheetCurrent;
            Helpers::drawTextC(win, font, making ? "being made" : cell.path.empty() ? "not made" : "...", colors.muted,
                               box.left + box.width / 2.f, box.top + box.height / 2.f - 8.f, type.helper);
        }
        // The file the list has says so when the words fit; its colour and
        // its frame say it in a narrow cell.
        std::string label = cell.label;
        if (kept && Helpers::fitText(font, cell.label + ", in the LoRA list", cellW, type.helper)
                        == cell.label + ", in the LoRA list")
            label += ", in the LoRA list";
        Helpers::drawTextC(win, font, Helpers::fitText(font, label, cellW, type.helper),
                           kept ? colors.greenLt : colors.text, box.left + box.width / 2.f, box.top + box.height + 3.f,
                           type.helper);
    }
}

// ── The grid of both pages ───────────────────────────────────────────────────

void TrainView::drawGrid(sf::RenderWindow& win, const sf::FloatRect& region, std::vector<Item>& list,
                         float& listScroll) {
    const auto& colors = Theme::instance().colors();
    if (list.empty() || region.width <= 0.f || region.height <= 0.f) return;

    // The last 8 pixels on the right are the scroll bar's.
    gridLayout = train::gridLayout(region.width - 8.f, list.size());
    gridRegion = region;
    scrollMax  = train::gridMaxScroll(gridLayout, region.height);
    listScroll = std::clamp(listScroll, 0.f, scrollMax);
    visible    = train::gridVisible(gridLayout, list.size(), listScroll, region.height);

    // Clipped to the region: a row half scrolled out does not draw over the header.
    const sf::View     before = win.getView();
    const sf::Vector2f wsz(static_cast<float>(win.getSize().x), static_cast<float>(win.getSize().y));
    sf::View clip(region);
    clip.setViewport({region.left / wsz.x, region.top / wsz.y, region.width / wsz.x, region.height / wsz.y});
    win.setView(clip);
    for (std::size_t i = visible.first; i < visible.last; ++i) {
        const train::GridBox box = train::gridBox(gridLayout, i);
        drawCell(win, list[i], region.left + box.x, region.top + box.y - listScroll);
    }
    win.setView(before);

    if (scrollMax > 0.f) {
        const float barH = std::max(24.f, region.height * (region.height / (region.height + scrollMax)));
        const float t    = listScroll / scrollMax;
        Helpers::drawRect(win, {region.left + region.width - 4.f, region.top + t * (region.height - barH), 3.f, barH},
                          colors.border);
    }
}

void TrainView::drawCell(sf::RenderWindow& win, const Item& item, float x, float y) {
    const auto& colors = Theme::instance().colors();
    const auto& type   = Theme::instance().typography();
    const float cell   = train::kGridCell;
    const bool  picker = mode == Mode::Picker;
    const bool  noCaption = !picker && item.caption.empty();
    // Greyed: not used by a training (dataset), or already copied (picker).
    const bool  grey = picker ? item.inDataset : (noCaption || item.leftOut);

    const bool marked = picker && item.ticked;
    Helpers::drawRect(win, {x, y, cell, cell}, colors.surfaceInset, marked ? colors.gold : colors.border,
                      marked ? 2.f : 1.f);
    if (item.thumbnail && item.thumbnail->getSize().x > 0 && item.thumbnail->getSize().y > 0) {
        const sf::Vector2u size = item.thumbnail->getSize();
        const float sc = std::min((cell - 8.f) / static_cast<float>(size.x), (cell - 8.f) / static_cast<float>(size.y));
        sf::Sprite sprite(*item.thumbnail);
        sprite.setScale(sc, sc);
        sprite.setPosition(x + (cell - static_cast<float>(size.x) * sc) / 2.f,
                           y + (cell - static_cast<float>(size.y) * sc) / 2.f);
        if (grey) sprite.setColor(sf::Color(255, 255, 255, 70));   // stays recognisable
        win.draw(sprite);
    } else {
        Helpers::drawTextC(win, font, item.thumbnailAsked ? "No preview" : "...", colors.muted,
                           x + cell / 2.f, y + cell / 2.f - 6.f, type.helper);
    }
    if (grey) {
        const std::string why = picker ? "In the dataset" : noCaption ? "No caption" : "Taken out";
        Helpers::drawRect(win, {x + 1.f, y + cell - 21.f, cell - 2.f, 20.f}, colors.overlay);
        Helpers::drawTextC(win, font, why, noCaption ? colors.injury : colors.muted,
                           x + cell / 2.f, y + cell - 19.f, type.compact, true);
    }
    // The tick: in the picker on what can be added, in the dataset on what has
    // a caption (an image without one cannot be selected).
    const train::GridBox box{x, y, cell, cell + train::kGridLabel};
    if (picker ? !item.inDataset : !noCaption)
        drawTick(win, box, picker ? item.ticked : !item.leftOut);

    Helpers::drawText(win, font, Helpers::fitText(font, item.name, cell, type.compact, true),
                      grey ? colors.muted : colors.text, x, y + cell + 3.f, type.compact, true);
    if (!item.caption.empty())
        Helpers::drawText(win, font, Helpers::fitText(font, item.caption, cell, type.helper),
                          colors.muted, x, y + cell + 19.f, type.helper);
}

void TrainView::drawTick(sf::RenderWindow& win, const train::GridBox& box, bool ticked) {
    const auto& colors = Theme::instance().colors();
    const train::GridBox t = train::gridTickBox(box);
    Helpers::drawRect(win, {t.x, t.y, t.w, t.h}, ticked ? colors.gold : colors.overlay,
                      ticked ? colors.goldLt : colors.muted, 1.f);
    if (!ticked) return;
    // A check mark of two strokes, dark on the filled box.
    sf::VertexArray mark(sf::Lines, 4);
    const sf::Color ink = colors.bg;
    mark[0] = {{t.x + 5.f, t.y + 11.f}, ink};
    mark[1] = {{t.x + 9.f, t.y + 16.f}, ink};
    mark[2] = {{t.x + 9.f, t.y + 16.f}, ink};
    mark[3] = {{t.x + 17.f, t.y + 6.f}, ink};
    win.draw(mark);
    for (std::size_t i = 0; i < 4; ++i) mark[i].position.x += 1.f;   // two pixels thick
    win.draw(mark);
}
