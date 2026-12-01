#include <string>
#include <SFML/Graphics/Color.hpp>
#include <SFML/System/String.hpp>
#include <sstream>

#include "Helpers.hpp"
#include "Theme.h"

namespace Helpers {

// Source strings are UTF-8. sf::Text::setString(const std::string&) interprets
// bytes as Latin-1, which mojibakes any multi-byte glyph (✓ ▶ • ✗ … · –).
// Decode explicitly so those render correctly.
static sf::String toSfString(const std::string& s) {
    return sf::String::fromUtf8(s.begin(), s.end());
}

// ─── Drawing helpers ──────────────────────────────────────────────────────────
void drawRect(sf::RenderTarget& rt, sf::FloatRect r, sf::Color fill, sf::Color border, float bw) {
    sf::RectangleShape s({r.width, r.height});
    s.setPosition(r.left, r.top);
    s.setFillColor(fill);
    if (bw > 0.f) { s.setOutlineColor(border); s.setOutlineThickness(-bw); }
    rt.draw(s);
}

void drawDividers(sf::RenderWindow& win) {
    const auto& theme = Theme::instance();
    const auto& m = theme.metrics();
    for (const float x : {static_cast<float>(m.leftSidebarWidth)}) {
        sf::RectangleShape line({1.f, static_cast<float>(m.windowHeight - m.headerHeight - m.logHeight)});
        line.setPosition(x, static_cast<float>(m.headerHeight));
        line.setFillColor(theme.colors().border);
        win.draw(line);
    }
}

void drawBar(sf::RenderTarget& rt, float x, float y, float w, float h, float pct,
             sf::Color fg, sf::Color bg) {
    drawRect(rt, {x, y, w, h}, bg);
    drawRect(rt, {x, y, std::max(2.f, w * std::min(1.f, pct)), h}, fg);
}

void drawText(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
              sf::Color color, float x, float y, unsigned size, bool bold) {
    sf::Text t;
    t.setFont(font);
    t.setString(toSfString(str));
    t.setCharacterSize(size);
    t.setFillColor(color);
    t.setStyle(bold ? sf::Text::Bold : sf::Text::Regular);
    t.setPosition(x, y);
    rt.draw(t);
}

std::string fitText(sf::Font& font, const std::string& str, float maxW,
                    unsigned size, bool bold) {
    sf::Text t;
    t.setFont(font);
    t.setCharacterSize(size);
    t.setStyle(bold ? sf::Text::Bold : sf::Text::Regular);
    auto width = [&](const std::string& s) {
        t.setString(toSfString(s));
        return t.getLocalBounds().width;
    };
    if (maxW <= 0.f) return {};
    if (width(str) <= maxW) return str;

    std::string cut = str;
    while (!cut.empty()) {
        // Drop one whole UTF-8 code point (continuation bytes are 10xxxxxx).
        while (!cut.empty() && (static_cast<unsigned char>(cut.back()) & 0xC0) == 0x80)
            cut.pop_back();
        if (!cut.empty()) cut.pop_back();
        if (width(cut + "...") <= maxW) return cut + "...";
    }
    return "...";
}

void drawTextC(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
               sf::Color color, float cx, float y, unsigned size, bool bold) {
    sf::Text t;
    t.setFont(font); t.setString(toSfString(str)); t.setCharacterSize(size);
    t.setFillColor(color);
    t.setStyle(bold ? sf::Text::Bold : sf::Text::Regular);
    t.setPosition(cx - t.getLocalBounds().width / 2.f, y);
    rt.draw(t);
}

void drawTextR(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
               sf::Color color, float rx, float y, unsigned size) {
    sf::Text t;
    t.setFont(font); t.setString(toSfString(str)); t.setCharacterSize(size);
    t.setFillColor(color);
    t.setPosition(rx - t.getLocalBounds().width, y);
    rt.draw(t);
}

float drawWrapped(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
                 sf::Color color, float x, float y, float maxW, unsigned size) {
    sf::Text t;
    t.setFont(font); t.setCharacterSize(size); t.setFillColor(color);
    std::istringstream ss(str);
    std::string word, line;
    float lineH = size + 4.f, totalH = 0;
    auto flush = [&]() {
        if (line.empty()) return;
        t.setString(toSfString(line));
        t.setPosition(x, y + totalH);
        rt.draw(t);
        totalH += lineH;
        line.clear();
    };
    while (ss >> word) {
        std::string test = line.empty() ? word : line + " " + word;
        t.setString(toSfString(test));
        if (t.getLocalBounds().width > maxW && !line.empty()) { flush(); line = word; }
        else line = test;
    }
    flush();
    return totalH;
}
} // namespace Helpers
