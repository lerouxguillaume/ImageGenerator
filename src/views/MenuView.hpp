#pragma once
#include <string>
#include <vector>
#include <SFML/Graphics.hpp>
#include "Screen.hpp"

class MenuView : public Screen {
public:
    sf::FloatRect btnImageGen;
    sf::FloatRect btnImportModel;
    sf::FloatRect btnTrain;

    void render(sf::RenderWindow& win) override;

private:
};
