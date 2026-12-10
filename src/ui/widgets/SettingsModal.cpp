#include "SettingsModal.hpp"
#include "../../ui/Buttons.hpp"
#include "../../ui/Helpers.hpp"
#include "../../ui/Theme.h"

using Helpers::drawRect;
using Helpers::drawText;
using Helpers::drawTextC;
using Helpers::wrapLines;

SingleLineTextField& SettingsModal::activeField() {
    return settingsUpscalerDirActive ? upscalerDirField
         : settingsLoraDirActive     ? loraDirField
         : settingsLlmModelDirActive ? llmModelDirField
                                     : outputDirField;
}

void SettingsModal::focusField(const SingleLineTextField& field) {
    settingsOutputDirActive   = &field == &outputDirField;
    settingsLlmModelDirActive = &field == &llmModelDirField;
    settingsLoraDirActive     = &field == &loraDirField;
    settingsUpscalerDirActive = &field == &upscalerDirField;
}

void SettingsModal::render(sf::RenderWindow& win, sf::Font& font) {
    const auto& theme = Theme::instance();
    const auto& colors = theme.colors();
    const float WIN_W_F = static_cast<float>(win.getSize().x);
    const float WIN_H_F = static_cast<float>(win.getSize().y);

    // Dim background
    sf::RectangleShape overlay({WIN_W_F, WIN_H_F});
    overlay.setFillColor(colors.overlay);
    win.draw(overlay);

    // Modal panel
    constexpr float envRowH = 84.f;
    constexpr float boxW = 560.f;
    const float     boxH = 330.f + (envRowShown ? envRowH : 0.f);
    const float boxX = (WIN_W_F - boxW) / 2.f;
    const float boxY = (WIN_H_F - boxH) / 2.f;
    drawRect(win, {boxX, boxY, boxW, boxH}, colors.panel2, colors.borderHi, 2.f);
    drawTextC(win, font, "Settings", colors.text, WIN_W_F / 2.f, boxY + 14.f, 15, true);

    constexpr float padX      = 20.f;
    constexpr float labelW    = 140.f;
    constexpr float browseW   = 38.f;
    constexpr float browseGap = 4.f;
    constexpr float fieldW    = 318.f;
    constexpr float fieldH    = 26.f;
    const float     fieldX    = boxX + padX + labelW;
    const SingleLineTextField::Style fieldStyle{colors.surfaceInset, colors.border,
                                                colors.borderHi, colors.text, colors.goldLt};

    // Row 1: output directory
    float rowY = boxY + 52.f;
    drawText(win, font, "Output directory:", colors.muted, boxX + padX, rowY + 6.f, 12);
    outputDirField.render(win, font, {fieldX, rowY, fieldW, fieldH},
                          settingsOutputDirActive, fieldStyle);
    settingsBtnBrowseOutput = {fieldX + fieldW + browseGap, rowY, browseW, fieldH};
    drawButton(win, settingsBtnBrowseOutput, "...", colors.panel, colors.text, false, 12, font);

    // Row 2: LLM model directory
    rowY += 48.f;
    drawText(win, font, "LLM model dir:", colors.muted, boxX + padX, rowY + 6.f, 12);
    llmModelDirField.render(win, font, {fieldX, rowY, fieldW, fieldH},
                            settingsLlmModelDirActive, fieldStyle);
    settingsBtnBrowseLlm = {fieldX + fieldW + browseGap, rowY, browseW, fieldH};
    drawButton(win, settingsBtnBrowseLlm, "...", colors.panel, colors.text, false, 12, font);
    if (llmLoading)
        drawText(win, font, "Loading...", colors.muted, fieldX, rowY + fieldH + 2.f, 10);

    // Row 3: LoRA directory
    rowY += 48.f;
    drawText(win, font, "LoRA directory:", colors.muted, boxX + padX, rowY + 6.f, 12);
    loraDirField.render(win, font, {fieldX, rowY, fieldW, fieldH},
                        settingsLoraDirActive, fieldStyle);
    settingsBtnBrowseLora = {fieldX + fieldW + browseGap, rowY, browseW, fieldH};
    drawButton(win, settingsBtnBrowseLora, "...", colors.panel, colors.text, false, 12, font);

    // Row 4: the folder of the upscalers
    rowY += 48.f;
    drawText(win, font, "Upscaler directory:", colors.muted, boxX + padX, rowY + 6.f, 12);
    upscalerDirField.render(win, font, {fieldX, rowY, fieldW, fieldH},
                            settingsUpscalerDirActive, fieldStyle);
    settingsBtnBrowseUpscaler = {fieldX + fieldW + browseGap, rowY, browseW, fieldH};
    drawButton(win, settingsBtnBrowseUpscaler, "...", colors.panel, colors.text, false, 12, font);

    // Row 5: the Python packages of the import. The state, a note of up to two
    // lines under it, then the buttons, right-aligned with the fields.
    envBtnPrimary = envBtnSecondary = {};
    if (envRowShown) {
        rowY += 48.f;
        const float rowW = fieldW + browseGap + browseW;
        drawText(win, font, "Python packages:", colors.muted, boxX + padX, rowY + 2.f, 12);
        drawText(win, font, envText, colors.text, fieldX, rowY + 2.f, 12);
        float ly = rowY + 20.f;
        for (const auto& line : wrapLines(font, envNote, rowW, 10, 2)) {
            drawText(win, font, line, colors.muted, fieldX, ly, 10);
            ly += 13.f;
        }
        constexpr float envBtnH = 24.f, primaryW = 210.f, secondaryW = 110.f;
        const float envBtnY = rowY + 50.f;
        float right = fieldX + rowW;
        if (!envPrimary.empty()) {
            envBtnPrimary = {right - primaryW, envBtnY, primaryW, envBtnH};
            drawButton(win, envBtnPrimary, envPrimary, colors.panel, colors.text, false, 11, font);
            right -= primaryW + 8.f;
        }
        if (!envSecondary.empty()) {
            envBtnSecondary = {right - secondaryW, envBtnY, secondaryW, envBtnH};
            drawButton(win, envBtnSecondary, envSecondary, colors.panel, colors.muted, false, 11, font);
        }
    }

    // Buttons
    constexpr float btnW = 100.f, btnH = 28.f;
    const float btnY = boxY + boxH - btnH - 16.f;
    settingsBtnCancel = {fieldX + fieldW - btnW * 2.f - 8.f, btnY, btnW, btnH};
    settingsBtnSave   = {fieldX + fieldW - btnW,              btnY, btnW, btnH};
    drawButton(win, settingsBtnCancel, "Cancel", colors.panel, colors.muted,  false, 12, font);
    drawButton(win, settingsBtnSave,   "Save",   colors.blue,  colors.goldLt, false, 12, font);

    // The graphics card, left of the buttons.
    if (!gpuLine.empty()) {
        const float lineW = settingsBtnCancel.left - 12.f - (boxX + padX);
        const auto lines = wrapLines(font, "GPU: " + gpuLine, lineW, 10, 2);
        float ly = btnY + (lines.size() > 1 ? 0.f : 8.f);
        for (const auto& line : lines) {
            drawText(win, font, line, colors.muted, boxX + padX, ly, 10);
            ly += 14.f;
        }
    }
}

bool SettingsModal::handleEvent(const sf::Event& e) {
    if (e.type == sf::Event::KeyPressed) {
        switch (e.key.code) {
        case sf::Keyboard::Tab:
            // Cycle: OutputDir → LlmDir → LoraDir → UpscalerDir → OutputDir
            focusField(settingsOutputDirActive     ? llmModelDirField
                       : settingsLlmModelDirActive ? loraDirField
                       : settingsLoraDirActive     ? upscalerDirField
                                                   : outputDirField);
            break;
        case sf::Keyboard::Enter:
            saveRequested = true;
            break;
        case sf::Keyboard::Escape:
            cancelRequested = true;
            break;
        default:
            // Editing keys: caret, selection, clipboard, undo.
            activeField().handleEvent(e);
            break;
        }
        return true;
    }

    if (e.type == sf::Event::TextEntered) {
        activeField().handleEvent(e);
        return true;
    }

    // Drag selection in the active field; a release ends any drag.
    if (e.type == sf::Event::MouseMoved)
        return activeField().handleEvent(e);
    if (e.type == sf::Event::MouseButtonReleased) {
        outputDirField.handleEvent(e);
        llmModelDirField.handleEvent(e);
        loraDirField.handleEvent(e);
        upscalerDirField.handleEvent(e);
        return false;
    }

    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left) {
        const sf::Vector2f pos{static_cast<float>(e.mouseButton.x),
                               static_cast<float>(e.mouseButton.y)};

        if (settingsBtnSave.contains(pos))   { saveRequested = true;   return true; }
        if (settingsBtnCancel.contains(pos)) { cancelRequested = true; return true; }

        if (envBtnPrimary.contains(pos))   { envClick = EnvClick::Primary;   return true; }
        if (envBtnSecondary.contains(pos)) { envClick = EnvClick::Secondary; return true; }

        if (settingsBtnBrowseOutput.contains(pos)) { browseTarget = BrowseTarget::OutputDir; return true; }
        if (settingsBtnBrowseLlm.contains(pos))    { browseTarget = BrowseTarget::LlmDir;    return true; }
        if (settingsBtnBrowseLora.contains(pos))   { browseTarget = BrowseTarget::LoraDir;   return true; }
        if (settingsBtnBrowseUpscaler.contains(pos)) { browseTarget = BrowseTarget::UpscalerDir; return true; }

        // Clicking a field focuses it and places the caret there.
        for (SingleLineTextField* field : {&outputDirField, &llmModelDirField, &loraDirField, &upscalerDirField}) {
            if (!field->contains(pos)) continue;
            focusField(*field);
            field->handleClick(pos);
            return true;
        }
        return true; // absorb all clicks while modal is open
    }

    return false;
}
