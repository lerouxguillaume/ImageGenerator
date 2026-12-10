#pragma once
#include <string>
#include <SFML/Graphics.hpp>
#include "SingleLineTextField.hpp"

// Settings modal overlay.
// Owns its own state, rendering, and keyboard/click handling.
// The controller opens it via open(), reads action flags, and calls save logic.
class SettingsModal {
public:
    // ── Editable fields (populated by open()) ────────────────────────────────
    // Read with .text(), loaded with .setText() (caret at the end).
    SingleLineTextField outputDirField;
    SingleLineTextField llmModelDirField;
    SingleLineTextField loraDirField;
    SingleLineTextField upscalerDirField;

    bool settingsOutputDirActive    = true;
    bool settingsLlmModelDirActive  = false;
    bool settingsLoraDirActive      = false;
    bool settingsUpscalerDirActive  = false;

    // ── Action flags (read and cleared by controller) ─────────────────────────
    bool saveRequested   = false;
    bool cancelRequested = false;

    enum class BrowseTarget { None, OutputDir, LlmDir, LoraDir, UpscalerDir };
    BrowseTarget browseTarget = BrowseTarget::None;
    // The path field a browse target fills in; nullptr for None. A new
    // configurable folder needs a value above, its button, and a line here.
    SingleLineTextField* browseField(BrowseTarget target) {
        switch (target) {
            case BrowseTarget::OutputDir: return &outputDirField;
            case BrowseTarget::LlmDir:    return &llmModelDirField;
            case BrowseTarget::LoraDir:   return &loraDirField;
            case BrowseTarget::UpscalerDir: return &upscalerDirField;
            case BrowseTarget::None:      break;
        }
        return nullptr;
    }

    // llmLoading is displayed inside the modal when true
    bool llmLoading = false;
    // The graphics card and its memory, as detected when the window was opened
    // (gpu::describe). Shown bottom left, read-only.
    std::string gpuLine;

    // The Python packages of the import (light / CUDA): a state, a note and up
    // to two buttons, all decided by the controller each frame
    // (pyenv::switchRow). Not part of Save / Cancel: a button acts at once.
    // The row is absent when `envRowShown` is false.
    bool        envRowShown = false;
    std::string envText;
    std::string envNote;
    std::string envPrimary;      // button labels; empty: no button
    std::string envSecondary;
    enum class EnvClick { None, Primary, Secondary };
    EnvClick    envClick = EnvClick::None;   // read and cleared by the controller

    // ── Interface ─────────────────────────────────────────────────────────────
    void render(sf::RenderWindow& win, sf::Font& font);

    // Returns true if the event was consumed by the modal.
    bool handleEvent(const sf::Event& e);

private:
    // Hit rects (written during render, read by handleEvent)
    sf::FloatRect settingsBtnBrowseOutput;
    sf::FloatRect settingsBtnBrowseLlm;
    sf::FloatRect settingsBtnBrowseLora;
    sf::FloatRect settingsBtnBrowseUpscaler;

    sf::FloatRect settingsBtnSave;
    sf::FloatRect settingsBtnCancel;
    sf::FloatRect envBtnPrimary;
    sf::FloatRect envBtnSecondary;

    SingleLineTextField& activeField();
    // Gives the keyboard to one of the folder fields and takes it from the others.
    void focusField(const SingleLineTextField& field);
};
