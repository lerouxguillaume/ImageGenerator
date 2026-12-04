#pragma once
#include <atomic>
#include <string>
#include <SFML/Graphics.hpp>
#include "MultiLineTextArea.hpp"

// Bottom LLM bar (visible only when LLM is available or loading).
// Collapsed: 44px toggle strip. Expanded: bar grows by the LLM expanded extra height, showing
// the instruction textarea below the toggle row.
class LlmBar {
public:
    // ── State (written by controller each update()) ───────────────────────────
    bool promptEnhancerAvailable = false;
    bool llmLoading              = false;
    // A generation is running: Enhance is drawn disabled and ignores clicks (the
    // LLM is unloaded for the run, loading it back would take the run's VRAM).
    bool generationBusy          = false;
    // The prompt is written in blocks: Enhance rewrites one text and is not
    // offered (drawn disabled, clicks ignored). Set by the controller.
    bool promptInBlocks          = false;

    // ── Instruction field ─────────────────────────────────────────────────────
    MultiLineTextArea instructionArea{500, 2};
    bool expanded  = false;
    bool enhancing = false;

    // Reason the last enhancement failed (empty = none). Set by the controller,
    // cleared when the next enhancement starts; shown left of the Enhance button.
    std::string lastError;

    // ── Action flag (cleared by controller after launching enhancement) ───────
    bool enhanceRequested = false;

    // ── Interface ─────────────────────────────────────────────────────────────
    void setRect(const sf::FloatRect& rect); // collapsed bar rect
    void render(sf::RenderWindow& win, sf::Font& font);

    // Returns true if the event was consumed.
    bool handleEvent(const sf::Event& e);

private:
    sf::FloatRect rect_;
    sf::FloatRect btnToggle_;
    sf::FloatRect btnEnhance_;
};
