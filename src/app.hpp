#pragma once
#include <SFML/Graphics.hpp>

#include "config/SettingsStore.hpp"
#include "views/MenuView.hpp"
#include "views/ImageGeneratorView.hpp"
#include "views/TrainView.hpp"
#include "controllers/MenuController.hpp"
#include "controllers/ImageGeneratorController.hpp"
#include "controllers/TrainController.hpp"

class App {
    // The settings must be declared before the controllers so they are
    // initialised first.
    settings::Store       settings;
    sf::RenderWindow      win;

    AppScreen             screen = AppScreen::MENU;
    MenuView              menuScreen;
    ImageGeneratorView    imageGenScreen;
    TrainView             trainScreen;
    MenuController        menuController;
    ImageGeneratorController imageGenController;
    TrainController       trainController;

public:
    // `pipeline`: the process's one (main()), which the screens generate on.
    explicit App(sd::Pipeline& pipeline);
    void run();
};
