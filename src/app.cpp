#include "app.hpp"

#include "config/SettingsStore.hpp"
#include "platform/ExecutablePath.hpp"
#include "platform/FileDialogs.hpp"
#include "platform/FileDrop.hpp"
#include "ui/Theme.h"
#include "managers/Logger.hpp"
#include "ui/Logo.hpp"
#include "ui/ModifierState.hpp"

#include <string>

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX                // MinGW's standard library headers define it too
#    define NOMINMAX              // keep std::max/std::min (used below) usable
#  endif
#  include <windows.h>
#endif

static constexpr unsigned MIN_WIN_W = 700u;
static constexpr unsigned MIN_WIN_H = 550u;

// Open maximized: fills the screen but keeps the title bar, window controls and
// taskbar (unlike sf::Style::Fullscreen). SFML 2.x has no portable maximize, so
// use the native call on Windows and fall back to sizing to the desktop mode.
// The initial 1280x800 VideoMode remains the "restore" size when un-maximized.
static void maximizeWindow(sf::RenderWindow& win) {
#ifdef _WIN32
    ShowWindow(win.getSystemHandle(), SW_MAXIMIZE);
#else
    const sf::VideoMode dm = sf::VideoMode::getDesktopMode();
    win.setPosition({0, 0});
    win.setSize({dm.width, dm.height});
#endif
}

App::App(sd::Pipeline& pipeline)
    : settings(platform::appPath("config.json"))
    , win(sf::VideoMode(Theme::instance().metrics().windowWidth,
                        Theme::instance().metrics().windowHeight),
          "Image generator", sf::Style::Close | sf::Style::Resize)
    , menuController(settings, pipeline)
    , imageGenController(settings, pipeline)
    , trainController(settings, pipeline)
{
    // A training takes the card: the Generate screen's models are given back first.
    trainController.setGiveBackModels([this] { return imageGenController.giveBackModels(); });
    // The sheet of the epochs makes its images with the Generate screen's settings.
    trainController.setSheetBasis([this](const std::string& modelId) {
        return imageGenController.sheetBasis(imageGenScreen, modelId);
    });
    trainController.setTryLora([this](const std::string& modelId, const std::string& loraFile,
                                      const std::string& trigger) {
        imageGenController.tryLora(modelId, loraFile, trigger);
    });
    Logger::info("app constructor");
    win.setFramerateLimit(60);

    const sf::Image icon = Logo::makeIconImage(128);
    win.setIcon(128, 128, icon.getPixelsPtr());

    maximizeWindow(win);
    // The file and folder choosers are opened as dialogs of this window.
    platform::setDialogOwner(reinterpret_cast<void*>(win.getSystemHandle()));   // NOLINT(performance-no-int-to-ptr)
    // Files dropped on the window (Windows): the Train screen's dataset page takes them.
    platform::enableFileDrop(reinterpret_cast<void*>(win.getSystemHandle()));   // NOLINT(performance-no-int-to-ptr)
}

void App::run() {
    Logger::info("Application run started");
    AppScreen shown = screen;
    while (win.isOpen()) {
        sf::Event e;
        win.clear(Theme::instance().colors().bg);

        if (screen != shown) {
            shown = screen;
            Logger::info(screen == AppScreen::ImageGenerator ? "Generate screen opened"
                         : screen == AppScreen::Train        ? "Train screen opened"
                                                             : "Menu screen opened");
            if (screen == AppScreen::Train) trainController.enter(trainScreen);
        }
        // A drop is wanted on the dataset page of the Train screen only.
        platform::setFileDropWanted(screen == AppScreen::Train && trainController.takesDroppedFiles(trainScreen));
        if (screen == AppScreen::ImageGenerator)
            imageGenController.update(imageGenScreen);
        else if (screen == AppScreen::Train)
            trainController.update(trainScreen);

        while (win.pollEvent(e)) {
            ui::modifiers::track(e);   // Shift state for Shift+click in the text fields
            if (e.type == sf::Event::Resized) {
                const unsigned w = std::max(e.size.width,  MIN_WIN_W);
                const unsigned h = std::max(e.size.height, MIN_WIN_H);
                if (w != e.size.width || h != e.size.height)
                    win.setSize({w, h});
                win.setView(sf::View(sf::FloatRect(0.f, 0.f,
                    static_cast<float>(win.getSize().x),
                    static_cast<float>(win.getSize().y))));
                continue;
            }
            if (screen == AppScreen::ImageGenerator)
                imageGenController.handleEvent(e, win, imageGenScreen, screen);
            else if (screen == AppScreen::Train)
                trainController.handleEvent(e, win, trainScreen, screen);
            else
                menuController.handleEvent(e, win, menuScreen, screen);
        }

        if (screen == AppScreen::ImageGenerator)
            imageGenScreen.render(win);
        else if (screen == AppScreen::Train)
            trainScreen.render(win);
        else {
            menuScreen.render(win);
            menuController.renderOverlay(win);
        }

        win.display();
    }
}
