#include "MultiLineTextArea.hpp"
#include "../Theme.h"
#include "../Helpers.hpp"
#include <SFML/Window/Clipboard.hpp>
#include <algorithm>

using namespace Helpers;

// ── Layout constants ──────────────────────────────────────────────────────────
static constexpr float    FIELD_PAD_X  = 8.f;
static constexpr float    FIELD_PAD_Y  = 6.f;
static constexpr float    FIELD_LINE_H = 17.f;  // font size 13 + 4px leading
static constexpr unsigned FIELD_FONT   = 13;

namespace {
int visibleLineCapacity(const sf::FloatRect& rect, int configuredVisibleLines) {
    const int fromHeight = static_cast<int>((rect.height - FIELD_PAD_Y * 2.f) / FIELD_LINE_H);
    return std::max(1, std::min(configuredVisibleLines, fromHeight));
}
}

// ── Constructor ───────────────────────────────────────────────────────────────

MultiLineTextArea::MultiLineTextArea(int charLimit, int visibleLines)
    : charLimit_(charLimit), visibleLines_(visibleLines)
{
    // Theme is a Meyers singleton (constructed on first access), so this is safe
    // from any construction order. Kept out of the header's member initializer to
    // avoid pulling Theme.h into the widget header.
    textColor_ = Theme::instance().colors().text;
}

// ── Widget interface ──────────────────────────────────────────────────────────

void MultiLineTextArea::setRect(const sf::FloatRect& rect) {
    rect_ = rect;
}

sf::FloatRect MultiLineTextArea::getRect() const {
    return rect_;
}

// ── Word-wrap layout ──────────────────────────────────────────────────────────

std::vector<MultiLineTextArea::VisualLine>
MultiLineTextArea::computeLines(sf::Font& font) const {
    std::vector<VisualLine> lines;
    if (text_.empty()) { lines.push_back({0, 0}); return lines; }

    const float maxW = rect_.width - FIELD_PAD_X * 2.f - 6.f; // 6px for scrollbar

    sf::Text t;
    t.setFont(font);
    t.setCharacterSize(FIELD_FONT);

    const int n = static_cast<int>(text_.size());
    int lineStart = 0;
    int lastBreak = -1;
    int idx = 0;
    while (idx < n) {
        if (text_[idx] == '\n') {
            lines.push_back({lineStart, idx});
            lineStart = idx + 1;
            lastBreak = -1;
            idx = lineStart;
            continue;
        }

        if (text_[idx] == ' ' || text_[idx] == '\t')
            lastBreak = idx;

        const std::string candidate = text_.substr(static_cast<size_t>(lineStart),
                                                   static_cast<size_t>(idx - lineStart + 1));
        t.setString(candidate);
        if (t.getLocalBounds().width > maxW) {
            if (lastBreak >= lineStart) {
                lines.push_back({lineStart, lastBreak});
                lineStart = lastBreak + 1;
                while (lineStart < n && text_[lineStart] == ' ')
                    ++lineStart;
                idx = std::max(lineStart, idx);
            } else {
                lines.push_back({lineStart, idx});
                lineStart = idx;
            }
            lastBreak = -1;
            continue;
        }
        ++idx;
    }
    lines.push_back({lineStart, n});
    return lines;
}

// ── Rendering ─────────────────────────────────────────────────────────────────

void MultiLineTextArea::render(sf::RenderWindow& win, sf::Font& font) {
    cachedFont_ = &font;
    const auto& colors = Theme::instance().colors();
    drawRect(win, rect_, colors.panel2, active_ ? colors.borderHi : colors.border, 1.f);

    // Selection highlight (drawn before text so text renders on top)
    if (active_ && allSelected_) {
        sf::RectangleShape sel({rect_.width - 2.f, rect_.height - 2.f});
        sel.setPosition(rect_.left + 1.f, rect_.top + 1.f);
        sel.setFillColor(sf::Color(42, 85, 138, 110));
        win.draw(sel);
    }

    lines_ = computeLines(font);

    // Find cursor's visual line
    int cursorLine = static_cast<int>(lines_.size()) - 1;
    for (int l = 0; l + 1 < static_cast<int>(lines_.size()); ++l) {
        if (cursor_ < lines_[l + 1].start) { cursorLine = l; break; }
    }

    // Auto-scroll so cursor stays visible — only when cursor actually moved,
    // so manual scroll isn't overridden every frame.
    const int visibleLines = visibleLineCapacity(rect_, visibleLines_);
    if (active_ && cursor_ != prevCursor_) {
        if (cursorLine < scrollLine_) scrollLine_ = cursorLine;
        if (cursorLine >= scrollLine_ + visibleLines)
            scrollLine_ = cursorLine - visibleLines + 1;
    }
    prevCursor_ = cursor_;
    scrollLine_ = std::clamp(scrollLine_, 0,
                             std::max(0, static_cast<int>(lines_.size()) - visibleLines));

    // Draw visible lines
    const int last = std::min(static_cast<int>(lines_.size()), scrollLine_ + visibleLines);
    for (int l = scrollLine_; l < last; ++l) {
        const auto [lStart, lEnd] = lines_[static_cast<size_t>(l)];
        std::string lineText = text_.substr(static_cast<size_t>(lStart),
                                            static_cast<size_t>(lEnd - lStart));
        if (active_ && !allSelected_ && l == cursorLine) {
            const int col = std::clamp(cursor_ - lStart, 0, static_cast<int>(lineText.size()));
            lineText.insert(static_cast<size_t>(col), "|");
        }
        const float ly = rect_.top + FIELD_PAD_Y
                        + static_cast<float>(l - scrollLine_) * FIELD_LINE_H;
        drawText(win, font, lineText, textColor_, rect_.left + FIELD_PAD_X, ly, FIELD_FONT);
    }

    // Scrollbar (only when content overflows)
    if (static_cast<int>(lines_.size()) > visibleLines) {
        const float trackH = rect_.height - FIELD_PAD_Y * 2.f;
        const float ratio  = static_cast<float>(visibleLines)
                           / static_cast<float>(lines_.size());
        const float thumbH = std::max(8.f, trackH * ratio);
        const float thumbY = rect_.top + FIELD_PAD_Y
                           + trackH * static_cast<float>(scrollLine_)
                                     / static_cast<float>(lines_.size());
        const float trackX = rect_.left + rect_.width - FIELD_PAD_X + 1.f;
        drawRect(win, {trackX, rect_.top + FIELD_PAD_Y, 4.f, trackH}, colors.panel);
        drawRect(win, {trackX, thumbY, 4.f, thumbH}, colors.border);
    }
}

// ── Input ─────────────────────────────────────────────────────────────────────

bool MultiLineTextArea::handleEvent(const sf::Event& e) {
    if (!active_) return false;

    // Helper: find which visual line the cursor is on
    auto findLine = [this]() {
        int l = static_cast<int>(lines_.size()) - 1;
        for (int i = 0; i + 1 < static_cast<int>(lines_.size()); ++i) {
            if (cursor_ < lines_[i + 1].start) { l = i; break; }
        }
        return l;
    };

    if (e.type == sf::Event::KeyPressed) {
        switch (e.key.code) {
        case sf::Keyboard::Left:
            allSelected_ = false;
            if (cursor_ > 0) --cursor_;
            return true;

        case sf::Keyboard::Right:
            allSelected_ = false;
            if (cursor_ < static_cast<int>(text_.size())) ++cursor_;
            return true;

        case sf::Keyboard::Up:
            allSelected_ = false;
            if (!lines_.empty()) {
                const int l = findLine();
                if (l > 0) {
                    const int col     = cursor_ - lines_[static_cast<size_t>(l)].start;
                    const int prevLen = lines_[static_cast<size_t>(l - 1)].end
                                      - lines_[static_cast<size_t>(l - 1)].start;
                    cursor_ = lines_[static_cast<size_t>(l - 1)].start
                             + std::min(col, prevLen);
                }
            }
            return true;

        case sf::Keyboard::Down:
            allSelected_ = false;
            if (!lines_.empty()) {
                const int l = findLine();
                if (l + 1 < static_cast<int>(lines_.size())) {
                    const int col     = cursor_ - lines_[static_cast<size_t>(l)].start;
                    const int nextLen = lines_[static_cast<size_t>(l + 1)].end
                                      - lines_[static_cast<size_t>(l + 1)].start;
                    cursor_ = lines_[static_cast<size_t>(l + 1)].start
                             + std::min(col, nextLen);
                }
            }
            return true;

        case sf::Keyboard::Home:
            allSelected_ = false;
            cursor_ = 0;
            return true;

        case sf::Keyboard::End:
            allSelected_ = false;
            cursor_ = static_cast<int>(text_.size());
            return true;

        case sf::Keyboard::BackSpace:
            if (allSelected_) {
                text_.clear(); cursor_ = 0; allSelected_ = false;
            } else if (!text_.empty() && cursor_ > 0) {
                --cursor_;
                text_.erase(static_cast<size_t>(cursor_), 1);
            }
            return true;

        case sf::Keyboard::Delete:
            if (allSelected_) {
                text_.clear(); cursor_ = 0; allSelected_ = false;
            } else if (cursor_ < static_cast<int>(text_.size())) {
                text_.erase(static_cast<size_t>(cursor_), 1);
            }
            return true;

        default:
            if (e.key.control) {
                if (e.key.code == sf::Keyboard::A) {
                    allSelected_ = true;
                    return true;
                }
                if (e.key.code == sf::Keyboard::C) {
                    sf::Clipboard::setString(text_);
                    return true;
                }
                if (e.key.code == sf::Keyboard::V) {
                    if (allSelected_) { text_.clear(); cursor_ = 0; allSelected_ = false; }
                    const std::string clip = sf::Clipboard::getString().toAnsiString();
                    for (char c : clip) {
                        // Line breaks / tabs separate words — keep them as a space
                        // instead of gluing "cat\ndog" into "catdog".
                        if (c == '\n' || c == '\r' || c == '\t') c = ' ';
                        if (static_cast<unsigned char>(c) >= 32
                            && static_cast<int>(text_.size()) < charLimit_) {
                            text_.insert(static_cast<size_t>(cursor_), 1, c);
                            ++cursor_;
                        }
                    }
                    return true;
                }
            }
            break;
        }
    }

    if (e.type == sf::Event::TextEntered) {
        const auto ch = e.text.unicode;
        // Select-all + type replaces the text, so it must work on a full field too.
        if (ch >= 32 && ch < 127
            && (allSelected_ || static_cast<int>(text_.size()) < charLimit_)) {
            if (allSelected_) { text_.clear(); cursor_ = 0; allSelected_ = false; }
            text_.insert(static_cast<size_t>(cursor_), 1, static_cast<char>(ch));
            ++cursor_;
            return true;
        }
    }

    return false;
}

void MultiLineTextArea::handleScroll(float delta) {
    const int lines = static_cast<int>(delta > 0 ? 1 : -1);
    scrollLine_ = std::max(0, scrollLine_ + lines);
}

bool MultiLineTextArea::canScroll() const {
    return static_cast<int>(lines_.size()) > visibleLineCapacity(rect_, visibleLines_);
}

void MultiLineTextArea::handleClick(sf::Vector2f pos) {
    if (!rect_.contains(pos)) return;
    active_      = true;
    allSelected_ = false;

    if (!cachedFont_ || lines_.empty()) return;

    // Which visual (scrolled) line was clicked?
    const float relY    = pos.y - rect_.top - FIELD_PAD_Y;
    const int visibleLines = visibleLineCapacity(rect_, visibleLines_);
    const int   visLine = std::clamp(static_cast<int>(relY / FIELD_LINE_H), 0, visibleLines - 1);
    const int   lineIdx = std::clamp(scrollLine_ + visLine, 0, static_cast<int>(lines_.size()) - 1);

    const auto& vl       = lines_[static_cast<size_t>(lineIdx)];
    const std::string lineText = text_.substr(static_cast<size_t>(vl.start),
                                              static_cast<size_t>(vl.end - vl.start));
    const float relX = pos.x - rect_.left - FIELD_PAD_X;

    // Find the character column closest to relX
    sf::Text t;
    t.setFont(*cachedFont_);
    t.setCharacterSize(FIELD_FONT);

    int bestCol = 0;
    for (int c = 1; c <= static_cast<int>(lineText.size()); ++c) {
        t.setString(lineText.substr(0, static_cast<size_t>(c)));
        const float wAt = t.getLocalBounds().width;
        if (wAt > relX) {
            t.setString(lineText.substr(0, static_cast<size_t>(c - 1)));
            bestCol = (relX - t.getLocalBounds().width < wAt - relX) ? c - 1 : c;
            break;
        }
        bestCol = c;
    }

    cursor_ = vl.start + bestCol;
}

// ── State accessors ───────────────────────────────────────────────────────────

void MultiLineTextArea::setText(const std::string& t) {
    text_        = t;
    cursor_      = static_cast<int>(t.size());
    allSelected_ = false;
    scrollLine_  = 0;
}

const std::string& MultiLineTextArea::getText() const {
    return text_;
}

bool MultiLineTextArea::isActive() const {
    return active_;
}

void MultiLineTextArea::setActive(bool active) {
    active_ = active;
    if (active_) {
        // Move cursor to end when activating programmatically
        cursor_ = static_cast<int>(text_.size());
        allSelected_ = false;
    }
}

void MultiLineTextArea::setTextColor(sf::Color c) {
    textColor_ = c;
}
