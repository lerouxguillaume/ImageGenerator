#pragma once
#include <filesystem>
#include <optional>
#include <cstdint>
#include <SFML/Graphics.hpp>

#include "../presenters/MenuPresenter.hpp"
#include "../views/MenuView.hpp"
#include "../config/AppConfig.hpp"
#include "../import/ModelImporter.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../ui/widgets/ImportModelModal.hpp"
#include "../job/DialogTask.hpp"

enum class AppScreen : std::uint8_t { MENU, Playing, ImageGenerator, Train };

class MenuController {
public:
    // `config` is the app's (read for the ControlNet folder, written for the
    // folder of the import chooser); it outlives this.
    explicit MenuController(AppConfig& config);

    void handleEvent(const sf::Event& event, sf::RenderWindow& win,
                     MenuView& screen, AppScreen& appScreen);

    // Called by App::run() after menuScreen.render() to draw modal overlays.
    void renderOverlay(sf::RenderWindow& win);

private:
    void handleClick(sf::Vector2f pos, MenuView& screen, AppScreen& appScreen);
    void openFilePicker();
    void handleModalActions();

    static std::filesystem::path managedModelsDir();
    static std::filesystem::path localDataDir(); // safe local path for venv (not on shared drives)
    // What earlier imports left in the two import folders is put right (a model
    // left in `<id>.old`, unfinished `.staging` exports), then the registry's
    // path is returned: `registry_` is built from this, so it reads the folders
    // as they are after that.
    static std::filesystem::path registryPathAfterCleanup(const AppConfig& config);

    AppConfig&            config_;
    MenuPresenter         presenter_;
    ModelImporter         importer_;
    ImportedModelRegistry registry_;
    ImportModelModal      modal_;
    bool                  showModal_ = false;
    // The file chooser of the import dialog, off the UI thread.
    DialogTask<std::string> fileDialog_;
    // The last file chosen here, for the session: the chooser opens on its
    // folder again, not on the one another chooser of the app used last. At
    // the first Browse of a session: the folder kept in config.json.
    std::string             lastPickedFile_;
    bool                  registeredThisRun_ = false;  // registry updated for the current import
};
