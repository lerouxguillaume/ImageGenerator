#include "SingleLineTextField.hpp"
#include "../ModifierState.hpp"

#include <SFML/System/Utf.hpp>
#include <SFML/Window/Clipboard.hpp>
#include <algorithm>
#include <cmath>
#include <iterator>

namespace {

constexpr float    kPadX     = 6.f;
constexpr unsigned kFontSize = 13;

// Pen advance of a UTF-8 string (trailing spaces included).
float textWidth(sf::Text& t, const std::string& s) {
    const sf::String u = sf::String::fromUtf8(s.begin(), s.end());
    t.setString(u);
    return t.findCharacterPos(u.getSize()).x;
}

} // namespace

SingleLineTextField::SingleLineTextField(int byteLimit, TextEditBuffer::Accept accept)
    : buf_(byteLimit, accept) {}

void SingleLineTextField::setText(const std::string& t) {
    buf_.setText(t);
    scrollX_  = 0.f;
    dragging_ = false;
}

void SingleLineTextField::render(sf::RenderWindow& win, sf::Font& font,
                                 const sf::FloatRect& rect, bool active, const Style& style) {
    rect_ = rect;
    font_ = &font;

    sf::RectangleShape box({rect.width, rect.height});
    box.setPosition(rect.left, rect.top);
    box.setFillColor(style.fill);
    box.setOutlineColor(active ? style.borderActive : style.border);
    box.setOutlineThickness(-1.f);
    win.draw(box);

    const std::string& text = buf_.text();
    const float textY = rect.top + (rect.height - static_cast<float>(kFontSize)) / 2.f - 1.f;
    const float maxW  = rect.width - kPadX * 2.f;

    sf::Text t;
    t.setFont(font);
    t.setCharacterSize(kFontSize);
    const auto widthTo = [&](int pos) {
        return textWidth(t, text.substr(0, static_cast<size_t>(pos)));
    };

    // Scroll just enough to keep the caret in view; an inactive field shows
    // its start.
    const float caretPx = widthTo(buf_.caret());
    if (!active) scrollX_ = 0.f;
    else {
        if (caretPx - scrollX_ > maxW) scrollX_ = caretPx - maxW;
        if (caretPx - scrollX_ < 0.f)  scrollX_ = caretPx;
        scrollX_ = std::clamp(scrollX_, 0.f, std::max(0.f, widthTo(static_cast<int>(text.size())) - maxW));
        if (caretPx - scrollX_ > maxW) scrollX_ = caretPx - maxW;   // caret at the very end
    }

    // Clip to the inside of the border: a long text must not spill over the
    // neighbouring button. (Window coordinates are pixels here.)
    // The view in place may itself be a clip (the scrolled body of the settings
    // rail): the field keeps to what that view shows, or a field scrolled half
    // out of it would draw over what lies beyond.
    const sf::View     saved = win.getView();
    const sf::Vector2f ws(static_cast<float>(win.getSize().x), static_cast<float>(win.getSize().y));
    const sf::FloatRect& vp = saved.getViewport();
    const sf::FloatRect shown{vp.left * ws.x, vp.top * ws.y, vp.width * ws.x, vp.height * ws.y};
    sf::FloatRect inner;
    if (!sf::FloatRect{rect.left + 1.f, rect.top + 1.f, rect.width - 2.f, rect.height - 2.f}
             .intersects(shown, inner))
        return;
    sf::View clip(inner);
    clip.setViewport({inner.left / ws.x, inner.top / ws.y, inner.width / ws.x, inner.height / ws.y});
    win.setView(clip);

    const float x0 = rect.left + kPadX - scrollX_;
    if (active && buf_.hasSelection()) {
        const float a = widthTo(buf_.selectionStart());
        const float b = widthTo(buf_.selectionEnd());
        sf::RectangleShape sel({b - a, static_cast<float>(kFontSize) + 5.f});
        sel.setPosition(x0 + a, textY - 1.f);
        sel.setFillColor(sf::Color(42, 85, 138, 150));
        win.draw(sel);
    }

    t.setString(sf::String::fromUtf8(text.begin(), text.end()));
    t.setFillColor(style.text);
    t.setPosition(x0, textY);
    win.draw(t);

    if (active) {
        sf::RectangleShape cur({1.f, static_cast<float>(kFontSize) + 3.f});
        cur.setFillColor(style.caret);
        cur.setPosition(x0 + caretPx, textY);
        win.draw(cur);
    }
    win.setView(saved);
}

int SingleLineTextField::positionAt(float x) const {
    if (!font_) return buf_.caret();
    const std::string& text = buf_.text();
    const float relX = x - rect_.left - kPadX + scrollX_;

    sf::Text t;
    t.setFont(*font_);
    t.setCharacterSize(kFontSize);

    int   best     = 0;
    float bestDist = std::abs(relX);
    for (int p = 0; p < static_cast<int>(text.size()); ) {
        p = buf_.nextBoundary(p);
        const float w = textWidth(t, text.substr(0, static_cast<size_t>(p)));
        const float d = std::abs(relX - w);
        if (d < bestDist) { bestDist = d; best = p; }
        if (w > relX) break;
    }
    return best;
}

void SingleLineTextField::handleClick(sf::Vector2f pos) {
    const bool shift = ui::modifiers::shift();
    const bool doubleClick = clickClock_.getElapsedTime().asMilliseconds() < 400
                          && std::abs(pos.x - lastClickX_) < 4.f;
    clickClock_.restart();
    lastClickX_ = pos.x;

    const int at = positionAt(pos.x);
    if (doubleClick) {
        buf_.selectWordAt(at);
        dragging_   = false;
        lastClickX_ = -100.f;
        return;
    }
    buf_.setCaret(at, shift);
    dragging_ = true;
}

bool SingleLineTextField::handleEvent(const sf::Event& e) {
    if (e.type == sf::Event::MouseButtonReleased && e.mouseButton.button == sf::Mouse::Left) {
        dragging_ = false;
        return false;
    }
    if (e.type == sf::Event::MouseMoved) {
        // The button is re-checked in case the release went to another widget.
        if (dragging_ && !sf::Mouse::isButtonPressed(sf::Mouse::Left)) dragging_ = false;
        if (!dragging_) return false;
        buf_.setCaret(positionAt(static_cast<float>(e.mouseMove.x)), /*extend=*/true);
        return true;
    }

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
        case sf::Keyboard::Home:      buf_.moveHome(shift); return true;
        case sf::Keyboard::End:       buf_.moveEnd(shift);  return true;
        case sf::Keyboard::BackSpace: buf_.backspace();     return true;
        case sf::Keyboard::Delete:    buf_.del();           return true;
        default:
            break;
        }
        if (!e.key.control) return false;
        switch (e.key.code) {
        case sf::Keyboard::A: buf_.selectAll(); return true;
        case sf::Keyboard::C:
            toClipboard(buf_.hasSelection() ? buf_.selectedText() : buf_.text());
            return true;
        case sf::Keyboard::X:
            if (buf_.hasSelection()) toClipboard(buf_.cut());
            return true;
        case sf::Keyboard::V: {
            const auto u8 = sf::Clipboard::getString().toUtf8();
            std::string clip(u8.begin(), u8.end());
            // A path or a name copied with its line break (or padding) must
            // not gain spaces at either end.
            const auto first = clip.find_first_not_of(" \t\r\n");
            const auto last  = clip.find_last_not_of(" \t\r\n");
            if (first != std::string::npos) buf_.insert(clip.substr(first, last - first + 1));
            return true;
        }
        case sf::Keyboard::Z: if (shift) buf_.redo(); else buf_.undo(); return true;
        case sf::Keyboard::Y: buf_.redo(); return true;
        default:
            return false;
        }
    }

    if (e.type == sf::Event::TextEntered) {
        const sf::Uint32 ch = e.text.unicode;
        if (ch >= 32 && ch != 127) {
            std::string utf8;
            sf::Utf8::encode(ch, std::back_inserter(utf8));
            buf_.insert(utf8, /*typing=*/true);
        }
        return true;
    }
    return false;
}
