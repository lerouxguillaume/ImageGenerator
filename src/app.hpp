#pragma once
#include <SFML/Graphics.hpp>

#include "config/AppConfig.hpp"
#include "views/MenuView.hpp"
#include "views/ImageGeneratorView.hpp"
#include "controllers/MenuController.hpp"
#include "controllers/ImageGeneratorController.hpp"

class App {
    // config must be declared before controllers so it is initialised first.
    AppConfig             config;
    sf::RenderWindow      win;

    AppScreen             screen = AppScreen::MENU;
    MenuView              menuScreen;
    ImageGeneratorView    imageGenScreen;
    MenuController        menuController;
    ImageGeneratorController imageGenController;

    // --debug-frames: F12 saves the frame as the app drew it (see app.cpp).
    bool                  debugFrames_ = false;

public:
    explicit App(bool debugFrames = false);
    void run();
};
