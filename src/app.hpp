#pragma once
#include <SFML/Graphics.hpp>

#include "config/AppConfig.hpp"
#include "views/MenuView.hpp"
#include "views/ImageGeneratorView.hpp"
#include "views/TrainView.hpp"
#include "controllers/MenuController.hpp"
#include "controllers/ImageGeneratorController.hpp"
#include "controllers/TrainController.hpp"

class App {
    // config must be declared before controllers so it is initialised first.
    AppConfig             config;
    sf::RenderWindow      win;

    AppScreen             screen = AppScreen::MENU;
    MenuView              menuScreen;
    ImageGeneratorView    imageGenScreen;
    TrainView             trainScreen;
    MenuController        menuController;
    ImageGeneratorController imageGenController;
    TrainController       trainController;

public:
    App();
    void run();
};
