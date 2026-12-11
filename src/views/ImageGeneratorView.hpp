#pragma once
#include "Screen.hpp"
#include "../ui/widgets/MenuBar.hpp"
#include "../ui/widgets/SettingsPanel.hpp"
#include "../ui/widgets/ResultPanel.hpp"
#include "../ui/widgets/LlmBar.hpp"
#include "../ui/widgets/SettingsModal.hpp"
#include "../ui/widgets/ChoiceModal.hpp"
#include "../enum/enums.hpp"

// Thin composition root for the image generator screen.
// All state and logic lives in the five component panels.
// The controller accesses panels directly via public members.
class ImageGeneratorView : public Screen {
public:
    // The result panel paints the mask of the settings panel's Edit session.
    ImageGeneratorView() { resultPanel.maskCanvas = &settingsPanel.editSession.mask(); }
    ImageGeneratorView(const ImageGeneratorView&)            = delete;
    ImageGeneratorView& operator=(const ImageGeneratorView&) = delete;

    MenuBar       menuBar;
    SettingsPanel settingsPanel;
    ResultPanel   resultPanel;
    LlmBar        llmBar;
    SettingsModal settingsModal;
    bool          showSettings = false;
    // A question asked before a run (the upscaler does not fit on the GPU).
    ChoiceModal   choiceModal;

    void render(sf::RenderWindow& win) override;
};
