#pragma once

#include <SFML/Window/Event.hpp>
#include <SFML/Window/Keyboard.hpp>

// Shift state for mouse actions (Shift+click). SFML mouse events carry no
// modifiers, so the state is tracked from the key events of the main loop:
// app.cpp feeds every event to ui::modifiers::track() before dispatching it.
//
// Polling sf::Keyboard::isKeyPressed(LShift / RShift) alone is not enough on
// Windows: a Shift injected without a left/right identity (automation tools,
// some remote-input paths) is reported on key events but by neither poll, so
// Shift+click silently selected nothing (QA pass 4, B9). The poll is kept as a
// fallback for a Shift that went down while the window had no focus.
namespace ui::modifiers {

inline bool g_shiftTracked = false;

inline void track(const sf::Event& e) {
    switch (e.type) {
    case sf::Event::KeyPressed:
        g_shiftTracked = e.key.shift
                      || e.key.code == sf::Keyboard::LShift
                      || e.key.code == sf::Keyboard::RShift;
        break;
    case sf::Event::KeyReleased:
        // X11 reports the modifier mask from before the release, so a released
        // Shift key still says shift=true: clear on the key code instead.
        if (e.key.code == sf::Keyboard::LShift || e.key.code == sf::Keyboard::RShift)
            g_shiftTracked = false;
        else
            g_shiftTracked = e.key.shift;
        break;
    case sf::Event::LostFocus:
        g_shiftTracked = false;   // the release will not reach this window
        break;
    default:
        break;
    }
}

inline bool shift() {
    return g_shiftTracked
        || sf::Keyboard::isKeyPressed(sf::Keyboard::LShift)
        || sf::Keyboard::isKeyPressed(sf::Keyboard::RShift);
}

} // namespace ui::modifiers
