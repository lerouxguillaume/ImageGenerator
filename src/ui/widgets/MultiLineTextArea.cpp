#include "MultiLineTextArea.hpp"
#include "../Theme.h"
#include "../Helpers.hpp"
#include <SFML/Window/Clipboard.hpp>
#include <SFML/Window/Keyboard.hpp>
#include <SFML/Window/Mouse.hpp>
#include <SFML/System/Utf.hpp>
#include <algorithm>
#include <cmath>
#include <iterator>

using namespace Helpers;

// ── Layout constants ──────────────────────────────────────────────────────────
static constexpr float    FIELD_PAD_X  = 8.f;
static constexpr float    FIELD_PAD_Y  = 6.f;
static constexpr float    FIELD_LINE_H = 17.f;  // font size 13 + 4px leading
static constexpr unsigned FIELD_FONT   = 13;

namespace {
// Width of a UTF-8 string up to its end (pen advance, trailing spaces included):
// the same measure for wrapping, the caret, the selection and click hit-testing.
float textWidth(sf::Text& t, const std::string& s) {
    const sf::String u = sf::String::fromUtf8(s.begin(), s.end());
    t.setString(u);
    return t.findCharacterPos(u.getSize()).x;
}

int visibleLineCapacity(const sf::FloatRect& rect, int configuredVisibleLines) {
    const int fromHeight = static_cast<int>((rect.height - FIELD_PAD_Y * 2.f) / FIELD_LINE_H);
    return std::max(1, std::min(configuredVisibleLines, fromHeight));
}
}

// ── Constructor ───────────────────────────────────────────────────────────────

MultiLineTextArea::MultiLineTextArea(int charLimit, int visibleLines)
    : buf_(charLimit), visibleLines_(visibleLines)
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
    const std::string& text_ = buf_.text();
    std::vector<VisualLine> lines;
    if (text_.empty()) { lines.push_back({0, 0}); return lines; }

    const float maxW = rect_.width - FIELD_PAD_X * 2.f - 6.f; // 6px for scrollbar

    sf::Text t;
    t.setFont(font);
    t.setCharacterSize(FIELD_FONT);

    // Steps one CHARACTER at a time (idx is always on a UTF-8 boundary), so a
    // line never starts or ends inside a multi-byte character.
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

        const int next = buf_.nextBoundary(idx);
        const std::string candidate = text_.substr(static_cast<size_t>(lineStart),
                                                   static_cast<size_t>(next - lineStart));
        if (textWidth(t, candidate) > maxW && idx > lineStart) {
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
        idx = next;
    }
    lines.push_back({lineStart, n});
    return lines;
}

// ── Rendering ─────────────────────────────────────────────────────────────────

void MultiLineTextArea::render(sf::RenderWindow& win, sf::Font& font) {
    cachedFont_ = &font;
    const auto& colors = Theme::instance().colors();
    drawRect(win, rect_, colors.panel2, active_ ? colors.borderHi : colors.border, 1.f);

    const std::string& text_ = buf_.text();
    const int cursor_ = buf_.caret();

    lines_ = computeLines(font);

    sf::Text measure;
    measure.setFont(font);
    measure.setCharacterSize(FIELD_FONT);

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
        const std::string lineText = text_.substr(static_cast<size_t>(lStart),
                                                  static_cast<size_t>(lEnd - lStart));
        const float lx = rect_.left + FIELD_PAD_X;
        const float ly = rect_.top + FIELD_PAD_Y
                        + static_cast<float>(l - scrollLine_) * FIELD_LINE_H;
        const auto xAt = [&](int pos) {
            const int col = std::clamp(pos - lStart, 0, lEnd - lStart);
            return lx + textWidth(measure, lineText.substr(0, static_cast<size_t>(col)));
        };

        // Selection highlight, under the text.
        if (active_ && buf_.hasSelection()) {
            const int a = std::max(buf_.selectionStart(), lStart);
            const int b = std::min(buf_.selectionEnd(), lEnd);
            // The selection running past this line's end (the wrap point or line
            // break is selected too) is shown as a little extra width.
            const bool runsOn = buf_.selectionEnd() > lEnd && buf_.selectionStart() <= lEnd;
            if (a < b || (runsOn && a <= lEnd)) {
                const float x0 = xAt(a);
                const float x1 = xAt(std::max(a, b)) + (runsOn ? 4.f : 0.f);
                drawRect(win, {x0, ly + 1.f, x1 - x0, FIELD_LINE_H - 1.f},
                         sf::Color(42, 85, 138, 150));
            }
        }

        drawText(win, font, lineText, textColor_, lx, ly, FIELD_FONT);

        // Caret: a thin bar at the measured position (it used to be a "|"
        // inserted into the line, which shifted the text after it).
        if (active_ && l == cursorLine)
            drawRect(win, {xAt(cursor_), ly + 1.f, 1.f, FIELD_LINE_H - 2.f}, textColor_);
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
    // A drag ends on release wherever the cursor is; not consumed, other
    // widgets track the release too.
    if (e.type == sf::Event::MouseButtonReleased && e.mouseButton.button == sf::Mouse::Left)
        dragging_ = false;

    if (!active_) return false;

    // Drag selection: the caret follows the cursor, the anchor stays put.
    // (The button state is re-checked: a release consumed by another widget
    // never reaches this function, and the drag must not outlive it.)
    if (e.type == sf::Event::MouseMoved && dragging_
        && !sf::Mouse::isButtonPressed(sf::Mouse::Left))
        dragging_ = false;
    if (e.type == sf::Event::MouseMoved && dragging_) {
        buf_.setCaret(positionAt({static_cast<float>(e.mouseMove.x),
                                  static_cast<float>(e.mouseMove.y)}), /*extend=*/true);
        return true;
    }

    // Up / Down need the wrapped layout: same byte column on the adjacent
    // visual line (the buffer snaps it to a character boundary).
    const auto moveVertically = [this](int dir, bool extend) {
        if (lines_.empty()) return;
        const int cursor = buf_.caret();
        int l = static_cast<int>(lines_.size()) - 1;
        for (int i = 0; i + 1 < static_cast<int>(lines_.size()); ++i) {
            if (cursor < lines_[static_cast<size_t>(i + 1)].start) { l = i; break; }
        }
        const int target = l + dir;
        if (target < 0 || target >= static_cast<int>(lines_.size())) return;
        const auto& from = lines_[static_cast<size_t>(l)];
        const auto& to   = lines_[static_cast<size_t>(target)];
        buf_.setCaret(to.start + std::min(cursor - from.start, to.end - to.start), extend);
    };
    const auto toClipboard = [](const std::string& s) {
        sf::Clipboard::setString(sf::String::fromUtf8(s.begin(), s.end()));
    };

    if (e.type == sf::Event::KeyPressed) {
        const bool shift = e.key.shift;
        switch (e.key.code) {
        case sf::Keyboard::Left:
            if (e.key.control) buf_.moveWordLeft(shift); else buf_.moveLeft(shift);
            return true;
        case sf::Keyboard::Right:
            if (e.key.control) buf_.moveWordRight(shift); else buf_.moveRight(shift);
            return true;
        case sf::Keyboard::Up:        moveVertically(-1, shift); return true;
        case sf::Keyboard::Down:      moveVertically(+1, shift); return true;
        case sf::Keyboard::Home:      buf_.moveHome(shift);      return true;
        case sf::Keyboard::End:       buf_.moveEnd(shift);       return true;
        case sf::Keyboard::BackSpace: buf_.backspace();          return true;
        case sf::Keyboard::Delete:    buf_.del();                return true;

        default:
            if (e.key.control) {
                switch (e.key.code) {
                case sf::Keyboard::A:
                    buf_.selectAll();
                    return true;
                case sf::Keyboard::C:
                    // No selection: the whole field, as before.
                    toClipboard(buf_.hasSelection() ? buf_.selectedText() : buf_.text());
                    return true;
                case sf::Keyboard::X:
                    if (buf_.hasSelection()) toClipboard(buf_.cut());
                    return true;
                case sf::Keyboard::V: {
                    // UTF-8, not toAnsiString(): that dropped every non-ASCII
                    // character. The buffer turns line breaks into spaces.
                    const auto u8 = sf::Clipboard::getString().toUtf8();
                    buf_.insert(std::string(u8.begin(), u8.end()));
                    return true;
                }
                case sf::Keyboard::Z:
                    if (shift) buf_.redo(); else buf_.undo();
                    return true;
                case sf::Keyboard::Y:
                    buf_.redo();
                    return true;
                default:
                    break;
                }
            }
            break;
        }
    }

    if (e.type == sf::Event::TextEntered) {
        // Control codes (also what Ctrl+letter produces) are not text.
        const sf::Uint32 ch = e.text.unicode;
        if (ch >= 32 && ch != 127) {
            std::string utf8;
            sf::Utf8::encode(ch, std::back_inserter(utf8));
            // A full field refuses the character, unless it replaces a selection.
            if (buf_.insert(utf8, /*typing=*/true)) return true;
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

int MultiLineTextArea::positionAt(sf::Vector2f pos) const {
    if (!cachedFont_ || lines_.empty()) return buf_.caret();

    // Which visual (scrolled) line?
    const float relY    = pos.y - rect_.top - FIELD_PAD_Y;
    const int visibleLines = visibleLineCapacity(rect_, visibleLines_);
    const int   visLine = std::clamp(static_cast<int>(std::floor(relY / FIELD_LINE_H)), 0, visibleLines - 1);
    const int   lineIdx = std::clamp(scrollLine_ + visLine, 0, static_cast<int>(lines_.size()) - 1);

    const auto& vl   = lines_[static_cast<size_t>(lineIdx)];
    const float relX = pos.x - rect_.left - FIELD_PAD_X;

    sf::Text t;
    t.setFont(*cachedFont_);
    t.setCharacterSize(FIELD_FONT);

    // The character boundary on that line closest to the point.
    const std::string& text = buf_.text();
    int   best     = vl.start;
    float bestDist = std::abs(relX);
    for (int p = vl.start; p < vl.end; ) {
        p = std::min(buf_.nextBoundary(p), vl.end);
        const float w = textWidth(t, text.substr(static_cast<size_t>(vl.start),
                                                 static_cast<size_t>(p - vl.start)));
        const float d = std::abs(relX - w);
        if (d < bestDist) { bestDist = d; best = p; }
        if (w > relX) break;
    }
    return best;
}

void MultiLineTextArea::handleClick(sf::Vector2f pos) {
    if (!rect_.contains(pos)) return;
    const bool wasActive = active_;
    active_ = true;

    const bool shift = sf::Keyboard::isKeyPressed(sf::Keyboard::LShift)
                    || sf::Keyboard::isKeyPressed(sf::Keyboard::RShift);
    // A second press at the same spot shortly after the first.
    const bool doubleClick = wasActive
        && clickClock_.getElapsedTime().asMilliseconds() < 400
        && std::abs(pos.x - lastClickPos_.x) < 4.f && std::abs(pos.y - lastClickPos_.y) < 4.f;
    clickClock_.restart();
    lastClickPos_ = pos;

    const int at = positionAt(pos);
    if (doubleClick) {
        buf_.selectWordAt(at);
        dragging_ = false;          // a drag would collapse the word selection
        lastClickPos_ = {-100.f, -100.f};   // a third press is a new single click
        return;
    }
    buf_.setCaret(at, shift && wasActive);
    dragging_ = true;
}

// ── State accessors ───────────────────────────────────────────────────────────

void MultiLineTextArea::setText(const std::string& t) {
    buf_.setText(t);
    scrollLine_ = 0;
}

void MultiLineTextArea::replaceTextUndoable(const std::string& t) {
    buf_.replaceAll(t);
}

const std::string& MultiLineTextArea::getText() const {
    return buf_.text();
}

bool MultiLineTextArea::isActive() const {
    return active_;
}

void MultiLineTextArea::setActive(bool active) {
    active_ = active;
    dragging_ = false;
    if (active_) {
        // Move cursor to end when activating programmatically
        buf_.moveEnd();
    }
}

void MultiLineTextArea::setTextColor(sf::Color c) {
    textColor_ = c;
}
