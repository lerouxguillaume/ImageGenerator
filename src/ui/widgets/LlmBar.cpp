#include "LlmBar.hpp"
#include <algorithm>
#include "../../ui/Theme.h"
#include "../../ui/Buttons.hpp"
#include "../../ui/Helpers.hpp"

using Helpers::drawRect;
using Helpers::drawText;

void LlmBar::setRect(const sf::FloatRect& rect) {
    rect_ = rect;
}

void LlmBar::render(sf::RenderWindow& win, sf::Font& font) {
    const auto& colors = Theme::instance().colors();
    const auto& metrics = Theme::instance().metrics();
    const float x = rect_.left;
    const float y = rect_.top;
    const float w = rect_.width;
    const float pad  = static_cast<float>(metrics.pad);
    const float barH = metrics.llmBarHeight;

    // Bar background + top border
    drawRect(win, rect_, colors.panel2);
    drawRect(win, {x, y, w, 1.f}, colors.border);

    // Toggle button (always in the top barH strip)
    const std::string toggleLabel = expanded ? "v LLM" : "> LLM";
    btnToggle_ = {x + pad, y + (barH - 22.f) / 2.f, 70.f, 22.f};
    drawButton(win, btnToggle_, toggleLabel, colors.panel, expanded ? colors.goldLt : colors.muted, false, 11, font);

    if (llmLoading) {
        drawText(win, font, "LLM loading...", colors.muted, x + pad + 80.f, y + (barH - 12.f) / 2.f, 11);
        btnEnhance_ = {};
    } else if (promptEnhancerAvailable) {
        const std::string enhLabel = enhancing ? "Enhancing..." : "Enhance";
        const sf::Color   enhCol   = (enhancing || generationBusy || promptInBlocks) ? colors.muted : colors.goldLt;
        btnEnhance_ = {x + w - pad - 100.f, y + (barH - 22.f) / 2.f, 100.f, 22.f};
        drawButton(win, btnEnhance_, enhLabel, colors.panel, enhCol, false, 11, font);
        // A failed enhance leaves the prompts untouched, so say why nothing changed.
        if (generationBusy && !enhancing) {
            drawText(win, font, "Enhance is available when the generation is done", colors.muted,
                     btnToggle_.left + btnToggle_.width + 10.f, y + (barH - 12.f) / 2.f, 11);
        } else if (promptInBlocks && !enhancing) {
            drawText(win, font, "Enhance works on a Classic prompt", colors.muted,
                     btnToggle_.left + btnToggle_.width + 10.f, y + (barH - 12.f) / 2.f, 11);
        } else if (!enhancing && !lastError.empty()) {
            const float textX = btnToggle_.left + btnToggle_.width + 10.f;
            const float maxW  = btnEnhance_.left - 10.f - textX;
            std::string msg = "Enhance failed: " + lastError;
            const auto maxChars = static_cast<std::size_t>(std::max(0.f, maxW / 6.f));
            if (msg.size() > maxChars)
                msg = maxChars > 3 ? msg.substr(0, maxChars - 3) + "..." : std::string{};
            drawText(win, font, msg, colors.red, textX, y + (barH - 12.f) / 2.f, 11);
        }
    } else {
        btnEnhance_ = {};
    }

    // ── Expanded section (below toggle row) ───────────────────────────────────
    if (expanded) {
        const float expandedY = y + barH;
        const float expandedH = rect_.height - barH;
        drawRect(win, {x, expandedY - 1.f, w, 1.f}, colors.border);

        constexpr float fieldH = 46.f;
        constexpr float labelW = 160.f;
        const float fieldW = w - pad * 2.f - labelW;
        const float fieldY = expandedY + (expandedH - fieldH) / 2.f;

        drawText(win, font, "Instruction (optional):", colors.muted, x + pad, fieldY + 4.f, 12);
        instructionArea.setRect({x + pad + labelW, fieldY, fieldW, fieldH});
        instructionArea.render(win, font);
    }
}

bool LlmBar::handleEvent(const sf::Event& e) {
    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left) {
        const sf::Vector2f pos{static_cast<float>(e.mouseButton.x),
                               static_cast<float>(e.mouseButton.y)};

        if (btnToggle_.contains(pos)) {
            expanded = !expanded;
            if (!expanded) instructionArea.setActive(false);
            return true;
        }
        if (promptEnhancerAvailable && !enhancing && !generationBusy && !promptInBlocks
            && btnEnhance_.contains(pos)) {
            enhanceRequested = true;
            return true;
        }
        if (expanded && instructionArea.getRect().contains(pos)) {
            instructionArea.handleClick(pos);
            return true;
        }
        if (rect_.contains(pos)) return true;
        return false;
    }

    if (e.type == sf::Event::MouseWheelScrolled && expanded) {
        const sf::Vector2f pos{static_cast<float>(e.mouseWheelScroll.x),
                               static_cast<float>(e.mouseWheelScroll.y)};
        if (instructionArea.getRect().contains(pos)) {
            instructionArea.handleScroll(e.mouseWheelScroll.delta > 0 ? -1.f : 1.f);
            return true;
        }
    }

    if (expanded && instructionArea.isActive()) {
        if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Tab) {
            instructionArea.setActive(false);
            return true;
        }
        if (instructionArea.handleEvent(e)) return true;
    }

    return false;
}
