#pragma once
#include <filesystem>
#include <optional>
#include <cstdint>
#include <SFML/Graphics.hpp>

#include "../views/MenuView.hpp"
#include "../config/SettingsStore.hpp"
#include "../import/ModelImporter.hpp"
#include "../ui/widgets/ImportModelModal.hpp"
#include "../job/DialogTask.hpp"

namespace sd { class Pipeline; }

enum class AppScreen : std::uint8_t { MENU, Playing, ImageGenerator, Train };

class MenuController {
public:
    // `settings` is the app's (read for the ControlNet folder, changed for the
    // folder of the import chooser); it outlives this.
    // `pipeline`: a re-import replaces the files of a model it may hold.
    MenuController(settings::Store& settings, sd::Pipeline& pipeline);

    void handleEvent(const sf::Event& event, sf::RenderWindow& win,
                     MenuView& screen, AppScreen& appScreen);

    // Called by App::run() after menuScreen.render() to draw modal overlays.
    void renderOverlay(sf::RenderWindow& win);

private:
    void handleClick(sf::Vector2f pos, MenuView& screen, AppScreen& appScreen);
    void openFilePicker();
    void handleModalActions();

    static std::filesystem::path localDataDir(); // safe local path for venv (not on shared drives)

    settings::Store&      settings_;
    const AppConfig&      config_;   // the store's, to read; a change goes through settings_
    ModelImporter         importer_;
    ImportModelModal      modal_;
    bool                  showModal_ = false;
    // The file chooser of the import dialog, off the UI thread.
    DialogTask<std::string> fileDialog_;
    // The last file chosen here, for the session: the chooser opens on its
    // folder again, not on the one another chooser of the app used last. At
    // the first Browse of a session: the folder kept in config.json.
    std::string             lastPickedFile_;
};
