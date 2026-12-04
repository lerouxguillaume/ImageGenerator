#pragma once
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>

// A question asked over the screen: a title, a message, and two to four
// buttons. The controller opens it, reads `chosen` once the user has clicked,
// and closes it. Escape, handled by the controller, is the same as closing
// without a choice. docs/70_ui/ui_architecture.md
class ChoiceModal {
public:
    struct Option {
        std::string label;
        bool        primary = false;   // drawn as the recommended answer
    };

    bool                open = false;
    std::string         title;
    std::string         message;       // word-wrapped; "\n" starts a new paragraph
    std::vector<Option> options;
    int                 chosen = -1;   // index in `options` once clicked; -1 before

    void ask(std::string titleText, std::string messageText, std::vector<Option> opts);
    void close();

    void render(sf::RenderWindow& win, sf::Font& font);
    // Returns true when the event was consumed (always, while open: the modal
    // covers the screen).
    bool handleEvent(const sf::Event& e);

private:
    std::vector<sf::FloatRect> buttons_;
};
