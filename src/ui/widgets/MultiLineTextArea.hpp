#pragma once
#include "base/Widget.h"
#include "../../text/TextEditBuffer.hpp"
#include <SFML/Graphics/Color.hpp>
#include <SFML/System/Clock.hpp>
#include <SFML/System/Vector2.hpp>
#include <SFML/Window/Event.hpp>
#include <string>
#include <vector>

// Self-contained multi-line editable text area.
// Owns its word-wrap layout, scroll position and focus state; the text, caret,
// selection and undo history live in a TextEditBuffer (headless, tested).
// The host controller calls handleEvent() / handleScroll() / handleClick() to
// forward input, and reads getText() / isActive() to query state.
class MultiLineTextArea : public Widget {
public:
    // charLimit: max characters allowed.
    // visibleLines: how many wrapped lines to show before scrolling (default 4).
    // charLimit is in bytes of UTF-8 (= characters for plain ASCII text).
    explicit MultiLineTextArea(int charLimit = 2000, int visibleLines = 4);

    // ── Widget interface ──────────────────────────────────────────────────────
    void          render(sf::RenderWindow& win, sf::Font& font) override;
    void          setRect(const sf::FloatRect& rect) override;
    sf::FloatRect getRect() const;

    // ── Input ─────────────────────────────────────────────────────────────────
    // Returns true if the event was consumed (so the caller can skip further routing).
    bool handleEvent(const sf::Event& e);
    // delta > 0 → scroll down, delta < 0 → scroll up (by |delta| lines).
    void handleScroll(float delta);
    // True when the wrapped text has more lines than the field shows, i.e. the
    // wheel has something to scroll here (else the host can scroll its panel).
    bool canScroll() const;
    // Left press: sets the field active when pos is inside the rect; no-op
    // otherwise. Places the caret (Shift held: extends the selection), a
    // double-click selects the word, and a drag selection starts — the following
    // MouseMoved / MouseButtonReleased must reach handleEvent().
    void handleClick(sf::Vector2f pos);

    // ── State ─────────────────────────────────────────────────────────────────
    // Loads a different text: caret at the end, undo history cleared.
    void               setText(const std::string& t);
    // Replaces the text as one undoable edit (Ctrl+Z restores the previous
    // text). For changes made on the user's behalf, e.g. an LLM enhancement.
    void               replaceTextUndoable(const std::string& t);
    const std::string& getText() const;
    bool               isActive() const;
    void               setActive(bool active);
    void               setTextColor(sf::Color c);

private:
    struct VisualLine { int start, end; }; // [start, end) byte range in text_

    // Compute pixel-accurate word-wrapped line layout for the current text.
    // Requires a font reference for glyph metrics.
    std::vector<VisualLine> computeLines(sf::Font& font) const;
    // Text position closest to a point (clamped to the visible lines, so a drag
    // may leave the field). Needs a rendered layout.
    int positionAt(sf::Vector2f pos) const;

    TextEditBuffer          buf_;
    int                     prevCursor_  = 0;
    bool                    active_      = false;
    std::vector<VisualLine> lines_;       // rebuilt each render() call
    int                     scrollLine_  = 0;
    sf::FloatRect           rect_;
    sf::Color               textColor_{}; // initialised from Theme::colors().text in the constructor
    int                     visibleLines_;
    sf::Font*               cachedFont_  = nullptr; // set each render(); used by handleClick
    bool                    dragging_    = false;   // left button held since a click in the field
    sf::Clock               clickClock_;            // double-click detection
    sf::Vector2f            lastClickPos_{-100.f, -100.f};
};
