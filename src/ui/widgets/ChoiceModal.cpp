#include "ChoiceModal.hpp"
#include "../../ui/Buttons.hpp"
#include "../../ui/Helpers.hpp"
#include "../../ui/Theme.h"

#include <algorithm>
#include <sstream>
#include <utility>

using Helpers::drawRect;
using Helpers::drawText;
using Helpers::drawTextC;
using Helpers::fitText;
using Helpers::wrapLines;

void ChoiceModal::ask(std::string titleText, std::string messageText, std::vector<Option> opts) {
    title   = std::move(titleText);
    message = std::move(messageText);
    options = std::move(opts);
    chosen  = -1;
    open    = true;
    buttons_.clear();
}

void ChoiceModal::close() {
    open   = false;
    chosen = -1;
    buttons_.clear();
}

void ChoiceModal::render(sf::RenderWindow& win, sf::Font& font) {
    if (!open) return;
    const auto& colors = Theme::instance().colors();
    const float winW = static_cast<float>(win.getSize().x);
    const float winH = static_cast<float>(win.getSize().y);

    sf::RectangleShape overlay({winW, winH});
    overlay.setFillColor(colors.overlay);
    win.draw(overlay);

    constexpr float padX = 20.f, btnH = 28.f, btnGap = 8.f, lineH = 17.f;
    constexpr unsigned textSize = 12;
    const float boxW = std::min(600.f, winW - 24.f);
    const float textW = boxW - 2.f * padX;

    // The message, paragraph by paragraph.
    std::vector<std::string> lines;
    {
        std::istringstream paragraphs(message);
        std::string paragraph;
        bool first = true;
        while (std::getline(paragraphs, paragraph)) {
            if (!first) lines.emplace_back();
            first = false;
            for (auto& line : wrapLines(font, paragraph, textW, textSize, 8))
                lines.push_back(std::move(line));
        }
    }

    const float boxH = 46.f + static_cast<float>(lines.size()) * lineH + 18.f + btnH + 16.f;
    const float boxX = (winW - boxW) / 2.f;
    const float boxY = (winH - boxH) / 2.f;
    drawRect(win, {boxX, boxY, boxW, boxH}, colors.panel2, colors.borderHi, 2.f);
    drawTextC(win, font, title, colors.text, winW / 2.f, boxY + 14.f, 15, true);

    float ty = boxY + 46.f;
    for (const auto& line : lines) {
        if (!line.empty()) drawText(win, font, line, colors.text, boxX + padX, ty, textSize);
        ty += lineH;
    }

    // Buttons share the width, in the order given.
    const int   n    = static_cast<int>(options.size());
    const float btnW = n > 0 ? (textW - btnGap * static_cast<float>(n - 1)) / static_cast<float>(n) : 0.f;
    const float btnY = boxY + boxH - btnH - 16.f;
    buttons_.assign(static_cast<std::size_t>(n), {});
    for (int i = 0; i < n; ++i) {
        const auto& opt = options[static_cast<std::size_t>(i)];
        const sf::FloatRect r{boxX + padX + static_cast<float>(i) * (btnW + btnGap), btnY, btnW, btnH};
        buttons_[static_cast<std::size_t>(i)] = r;
        drawButton(win, r, fitText(font, opt.label, btnW - 10.f, textSize),
                   opt.primary ? colors.blue : colors.panel,
                   opt.primary ? colors.goldLt : colors.text, false, textSize, font);
    }
}

bool ChoiceModal::handleEvent(const sf::Event& e) {
    if (!open) return false;
    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left) {
        const sf::Vector2f pos{static_cast<float>(e.mouseButton.x), static_cast<float>(e.mouseButton.y)};
        for (std::size_t i = 0; i < buttons_.size(); ++i)
            if (buttons_[i].contains(pos)) { chosen = static_cast<int>(i); break; }
    }
    return true;
}
