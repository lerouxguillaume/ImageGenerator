#include "Screen.hpp"
#include "../ui/Theme.h"

Screen::Screen() {
    // Same system font as the theme; when none loads, text is invisible (the
    // theme throws before that can happen).
    Theme::loadSystemFont(font);
    const auto& m = Theme::instance().metrics();
    midRect = {static_cast<float>(m.leftSidebarWidth), static_cast<float>(m.headerHeight),
               static_cast<float>(m.windowWidth - m.leftSidebarWidth),
               static_cast<float>(m.windowHeight - m.headerHeight - m.logHeight)};
}

sf::Vector2f Screen::localPosMid(sf::Vector2f screenPos) const {
    return {screenPos.x - midRect.left, screenPos.y - midRect.top};
}

bool Screen::inMid(sf::Vector2f screenPos) const {
    return midRect.contains(screenPos);
}
