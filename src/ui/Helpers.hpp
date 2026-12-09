#pragma once
#include <string>
#include <vector>
#include <SFML/Graphics/Font.hpp>
#include <SFML/Graphics/RenderTarget.hpp>
#include <SFML/Graphics/RenderWindow.hpp>

#include "../enum/enums.hpp"

// ─── Drawing helpers ──────────────────────────────────────────────────────────
namespace Helpers {
    void drawRect(sf::RenderTarget& rt, sf::FloatRect r, sf::Color fill,
                  sf::Color border = sf::Color::Transparent, float bw = 0.f);
    void drawDividers(sf::RenderWindow& win);
    void drawBar(sf::RenderTarget& rt, float x, float y, float w, float h, float pct,
                 sf::Color fg, sf::Color bg = {40,30,15,255});
    void drawText(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
                  sf::Color color, float x, float y, unsigned size = 14, bool bold = false);
    void drawTextC(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
                   sf::Color color, float cx, float y, unsigned size = 14, bool bold = false);
    void drawTextR(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
                   sf::Color color, float rx, float y, unsigned size = 14);
    // Returns `str` shortened with a trailing "..." so it renders within maxW
    // pixels at `size` (unchanged when it already fits). UTF-8 safe.
    std::string fitText(sf::Font& font, const std::string& str, float maxW,
                        unsigned size = 14, bool bold = false);
    // The same for a path: cut in the middle with "...", so that the end (the
    // file or folder name) stays whole as long as it can. About a third of
    // what is kept is the start.
    std::string fitPath(sf::Font& font, const std::string& str, float maxW,
                        unsigned size = 14, bool bold = false);
    // Word-wraps `str` to maxW pixels at `size`, at most maxLines lines. Text that
    // does not fit is cut on the last line with a trailing "..." (see fitText).
    std::vector<std::string> wrapLines(sf::Font& font, const std::string& str, float maxW,
                                       unsigned size = 12, size_t maxLines = 4);
    float drawWrapped(sf::RenderTarget& rt, sf::Font& font, const std::string& str,
                      sf::Color color, float x, float y, float maxW, unsigned size = 12);
}
