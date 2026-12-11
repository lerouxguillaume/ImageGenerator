#include "MenuController.hpp"
#include "../import/ModelStore.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/FileDialogs.hpp"
#include "../sd/ort/SdPipeline.hpp"

#include <cstdlib>
#include <filesystem>

std::filesystem::path MenuController::localDataDir() {
    return platform::localDataDir();
}

// ── Constructor ───────────────────────────────────────────────────────────────

MenuController::MenuController(AppConfig& config)
    : config_(config)
    , importer_(platform::executableDir() / "scripts", model_store::modelsDir(), localDataDir())
{
    // What earlier imports left is put right, and a lost model list rebuilt,
    // before anything reads the list (built once, at start).
    model_store::repairAtStart(model_store::modelsDir(), platform::appPath(config.controlnetDir));

    // A re-import replaces a model that may be loaded, or in use by a running
    // generation: the swap waits for the run and unloads the model first.
    importer_.setReplaceGuard([](const std::function<void()>& replace) {
        sd::withLoadedModelsReleased(replace);
    });
}

// ── Event handling ────────────────────────────────────────────────────────────

void MenuController::handleEvent(const sf::Event& e, sf::RenderWindow& win,
                                 MenuView& screen, AppScreen& appScreen) {
    if (showModal_) {
        const bool consumed = modal_.handleEvent(e, win);
        handleModalActions();
        if (consumed) return;
    }

    if (e.type == sf::Event::Closed) win.close();
    if (e.type == sf::Event::KeyPressed && e.key.code == sf::Keyboard::Escape) {
        if (showModal_) showModal_ = false;
        else win.close();
        return;
    }
    if (e.type == sf::Event::MouseButtonPressed && e.mouseButton.button == sf::Mouse::Left)
        handleClick(win.mapPixelToCoords({e.mouseButton.x, e.mouseButton.y}), screen, appScreen);
}

void MenuController::handleClick(sf::Vector2f pos, MenuView& screen, AppScreen& appScreen) {
    if (screen.btnImageGen.contains(pos)) {
        appScreen = AppScreen::ImageGenerator;
    } else if (screen.btnTrain.contains(pos)) {
        appScreen = AppScreen::Train;
    } else if (screen.btnImportModel.contains(pos)) {
        showModal_ = true;
        importer_.reset();
    }
}

// ── Overlay render + modal action dispatch ────────────────────────────────────

void MenuController::renderOverlay(sf::RenderWindow& win) {
    if (!showModal_) return;

    modal_.syncFrom(importer_);
    modal_.render(win);
    handleModalActions();
}

void MenuController::handleModalActions() {
    // A finished import is in the model list already: the importer adds it
    // before it says Done, so no action below (each resets the importer) can
    // drop it.
    if (modal_.closeRequested) {
        modal_.closeRequested = false;
        if (!importer_.isRunning()) {
            showModal_ = false;
            importer_.reset();
        }
        return;
    }

    if (modal_.browseRequested) {
        // The dialog runs on its own thread, so this window keeps drawing (an
        // import's progress too). A click with the dialog open is dropped.
        modal_.browseRequested = false;
        // On the folder of the file in the field, else of the last one chosen
        // here, else the one of the session before (config.json); with none of
        // them, where the system opens it.
        const std::string& near = !modal_.filePath.empty()  ? modal_.filePath
                                : !lastPickedFile_.empty()  ? lastPickedFile_
                                                            : config_.importDir;
        fileDialog_.start([startDir = platform::dialogStartFolder(near, platform::executableDir())] {
            return platform::pickFile("Select safetensors model",
                                      {"Safetensors files", {"*.safetensors"}}, startDir);
        });
        return;
    }
    if (const auto picked = fileDialog_.poll(); picked && !picked->empty()) {
        modal_.filePath = *picked;
        lastPickedFile_ = *picked;
        // Kept for the next start. Saved now: nothing else on this screen
        // writes config.json.
        const std::string folder = std::filesystem::path(*picked).parent_path().string();
        if (!folder.empty() && folder != config_.importDir) {
            config_.importDir = folder;
            config_.save(platform::appPath("config.json"));
        }
        // The header only, no tensor data: what the file is shows at once in
        // the dialog, before Import (a LoRA is named before it is refused).
        modal_.pickedInspection = SafetensorsInspector::inspect(*picked);
        // A new file after a finished run: clear that run's result from the
        // dialog (no-op while an import is running).
        importer_.reset();
    }

    if (modal_.importRequested) {
        modal_.importRequested = false;
        importer_.reset();
        // Read at each import: the folder is a setting (config.json).
        importer_.setControlNetDir(platform::appPath(config_.controlnetDir));
        importer_.start(modal_.filePath, modal_.archArg());
        return;
    }

    if (modal_.cancelRequested) {
        modal_.cancelRequested = false;
        importer_.cancel();
        return;
    }
}
