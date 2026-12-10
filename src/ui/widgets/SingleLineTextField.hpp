#pragma once
#include "../../text/TextEditBuffer.hpp"
#include <SFML/Graphics.hpp>
#include <string>

// One-line editable text field (Settings folders, preset name, seed, LoRA
// strength). Editing goes through TextEditBuffer, so it behaves like the prompt
// fields: selection, cut / copy / paste, undo, UTF-8, mouse. The text scrolls
// horizontally to keep the caret in view and is clipped to the field, and to
// the view it is drawn in (a field in a scrolled panel).
//
// The host decides which field is active and keeps Tab / Enter / Escape for
// itself: handleEvent() only takes editing keys, text input and drag moves.
class SingleLineTextField {
public:
    struct Style {
        sf::Color fill, border, borderActive, text, caret;
    };

    // accept: rule on the text for a numeric field (text_input::...), see
    // TextEditBuffer::insert(). nullptr = any text.
    explicit SingleLineTextField(int byteLimit = 1024, TextEditBuffer::Accept accept = nullptr);

    const std::string& text() const { return buf_.text(); }
    bool empty() const { return buf_.text().empty(); }
    // Loads a text: caret at the end, undo history cleared.
    void setText(const std::string& t);
    void clear() { setText({}); }

    // Draws the field and remembers where it is for the mouse.
    void render(sf::RenderWindow& win, sf::Font& font, const sf::FloatRect& rect,
                bool active, const Style& style);
    bool contains(sf::Vector2f pos) const { return rect_.contains(pos); }

    // Left press inside the field: caret (Shift: extend), double-click = word,
    // and the start of a drag selection.
    void handleClick(sf::Vector2f pos);
    // Editing keys, typed text, drag. True if the event was used. Only call it
    // for the active field (mouse release may go to every field).
    bool handleEvent(const sf::Event& e);

private:
    int positionAt(float x) const;

    TextEditBuffer buf_;
    sf::FloatRect  rect_;
    sf::Font*      font_     = nullptr;   // set by render()
    float          scrollX_  = 0.f;
    bool           dragging_ = false;
    sf::Clock      clickClock_;
    float          lastClickX_ = -100.f;
};
