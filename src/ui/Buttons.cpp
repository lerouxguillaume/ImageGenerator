#include "Buttons.hpp"

#include <cmath>

#include <SFML/Graphics/Text.hpp>

#include "Helpers.hpp"
#include "Theme.h"

void drawButton(sf::RenderTarget& rt, sf::FloatRect r, const std::string& label,
                sf::Color bg, sf::Color tc, bool disabled, unsigned sz, sf::Font& font) {
    const auto& theme = Theme::instance();
    const auto& colors = theme.colors();
    const auto& metrics = theme.metrics();
    const sf::Color actual = disabled ? colors.buttonDisabledBg : bg;
    Helpers::drawRect(rt,
                      {r.left, r.top + metrics.shadowOffset, r.width, r.height},
                      colors.shadow,
                      sf::Color::Transparent,
                      0.f);
    Helpers::drawRect(rt, r, actual, colors.border, metrics.borderWidth);
    Helpers::drawRect(rt,
                      {r.left + 1.f, r.top + 1.f, r.width - 2.f, 1.f},
                      disabled ? colors.border : colors.borderHi,
                      sf::Color::Transparent,
                      0.f);
    sf::Text t;
    // Labels are UTF-8; decode so multibyte glyphs (×, ▾, …) don't render as tofu.
    t.setFont(font); t.setString(sf::String::fromUtf8(label.begin(), label.end())); t.setCharacterSize(sz);
    t.setFillColor(disabled ? colors.muted : tc);
    t.setStyle(sf::Text::Bold);
    // Whole pixels, as Helpers::drawText: centred between two pixels, the label
    // lost a row of pixels at most positions of a scrolled rail (seen on
    // 2026-12-08: 9 rows for 10 at four scroll positions in five).
    t.setPosition(std::round(r.left + (r.width  - t.getLocalBounds().width)  / 2.f),
                  std::round(r.top  + (r.height - t.getLocalBounds().height) / 2.f - 2.f));
    rt.draw(t);
}
