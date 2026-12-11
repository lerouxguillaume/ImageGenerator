#include <string>
#include <SFML/Graphics/Color.hpp>
#include <SFML/System/String.hpp>
#include <sstream>
#include <cmath>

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
    // Whole pixels: between two pixels a one-pixel-high glyph (the underscore)
    // can fall out of the drawing.
    t.setPosition(std::round(x), std::round(y));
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

std::string fitPath(sf::Font& font, const std::string& str, float maxW,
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

    // Where each UTF-8 code point starts, and the end.
    std::vector<std::size_t> at;
    for (std::size_t i = 0; i < str.size(); ++i)
        if ((static_cast<unsigned char>(str[i]) & 0xC0) != 0x80) at.push_back(i);
    at.push_back(str.size());
    const std::size_t points = at.size() - 1;
    for (std::size_t kept = points; kept-- > 0;) {
        const std::size_t head = kept / 3, tail = kept - head;
        const std::string cut = str.substr(0, at[head]) + "..." + str.substr(at[points - tail]);
        if (width(cut) <= maxW) return cut;
    }
    return "...";
}

void drawTextC(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
               sf::Color color, float cx, float y, unsigned size, bool bold) {
    sf::Text t;
    t.setFont(font); t.setString(toSfString(str)); t.setCharacterSize(size);
    t.setFillColor(color);
    t.setStyle(bold ? sf::Text::Bold : sf::Text::Regular);
    t.setPosition(std::round(cx - t.getLocalBounds().width / 2.f), std::round(y));
    rt.draw(t);
}

void drawTextR(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
               sf::Color color, float rx, float y, unsigned size) {
    sf::Text t;
    t.setFont(font); t.setString(toSfString(str)); t.setCharacterSize(size);
    t.setFillColor(color);
    t.setPosition(std::round(rx - t.getLocalBounds().width), std::round(y));
    rt.draw(t);
}

std::vector<std::string> wrapLines(sf::Font& font, const std::string& str, float maxW,
                                   unsigned size, size_t maxLines) {
    std::vector<std::string> lines;
    if (maxLines == 0 || maxW <= 0.f) return lines;
    sf::Text t;
    t.setFont(font); t.setCharacterSize(size);
    auto fits = [&](const std::string& s) {
        t.setString(toSfString(s));
        return t.getLocalBounds().width <= maxW;
    };
    // Split into words; a word wider than the box on its own (a file path, say)
    // is broken into box-wide pieces at UTF-8 code point boundaries.
    std::vector<std::string> words;
    {
        std::istringstream ss(str);
        std::string word;
        while (ss >> word) {
            while (!fits(word)) {
                size_t cut = 0, next = 0;
                while (next < word.size()) {
                    size_t n = next + 1;
                    while (n < word.size() && (static_cast<unsigned char>(word[n]) & 0xC0) == 0x80) ++n;
                    if (!fits(word.substr(0, n))) break;
                    cut = next = n;
                }
                if (cut == 0 || cut >= word.size()) break;   // not even one glyph fits
                words.push_back(word.substr(0, cut));
                word.erase(0, cut);
            }
            words.push_back(word);
        }
    }
    std::string line;
    for (size_t i = 0; i < words.size(); ++i) {
        const std::string test = line.empty() ? words[i] : line + " " + words[i];
        if (line.empty() || fits(test)) { line = test; continue; }
        if (lines.size() + 1 == maxLines) {
            // Out of lines: mark the cut on the last one.
            line = fitText(font, test + " ...", maxW, size);
            break;
        }
        lines.push_back(line);
        line = words[i];
    }
    if (!line.empty()) lines.push_back(line);
    return lines;
}

float drawWrapped(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
                 sf::Color color, float x, float y, float maxW, unsigned size) {
    sf::Text t;
    t.setFont(font); t.setCharacterSize(size); t.setFillColor(color);
    std::istringstream ss(str);
    std::string word, line;
    float lineH = static_cast<float>(size) + 4.f, totalH = 0;
    auto flush = [&]() {
        if (line.empty()) return;
        t.setString(toSfString(line));
        t.setPosition(std::round(x), std::round(y + totalH));   // whole pixels, as drawText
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
