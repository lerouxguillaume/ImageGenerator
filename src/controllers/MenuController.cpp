#include "MenuController.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../import/ImportPlan.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/FileDialogs.hpp"
#include "../sd/SdPipeline.hpp"

#include <cstdlib>
#include <filesystem>

std::filesystem::path MenuController::managedModelsDir() {
    return platform::executableDir() / "models" / "imported";
}

std::filesystem::path MenuController::localDataDir() {
    // On Windows the app may run from a shared/network drive (e.g. VirtualBox
    // sf_shared_vm). Python venv creation fails on such paths because they
    // don't support symlinks. Use %LOCALAPPDATA% instead which is always local.
#ifdef _WIN32
    const char* base = std::getenv("LOCALAPPDATA");
    if (base && *base)
        return std::filesystem::path(base) / "ImageGenerator";
#endif
    return platform::executableDir();
}

// ── Start: what earlier imports left behind ───────────────────────────────────

std::filesystem::path MenuController::registryPathAfterCleanup(const AppConfig& config) {
    // Only the first instance cleans up: for a second one, a staging folder or
    // an `<id>.old` can belong to an import that is running in the first.
    if (!Logger::isPrimaryInstance()) {
        Logger::info("Import: another instance is running; what earlier imports left is not touched");
        return managedModelsDir() / "registry.json";
    }

    // First the models a swap left aside: the staging cleanup below must not
    // run while `<id>.old` is the only copy of a model.
    const auto recover = [](const std::filesystem::path& dir, const char* what) {
        const import_plan::ReplacedRecovery r = import_plan::recoverReplaced(dir);
        for (const std::string& id : r.restored)
            Logger::info(std::string("Import: the ") + what + " " + id + " was left in " + id
                         + ".old by a replacement that did not end; put back");
        for (const std::string& id : r.removed)
            Logger::info(std::string("Import: removed ") + id + ".old, left by the replacement of the "
                         + what + " " + id);
        for (const std::string& id : r.kept)
            Logger::error(std::string("Import: ") + id + ".old holds an earlier copy of the " + what
                          + " " + id + " and was left as it is, in " + dir.string());
    };
    recover(managedModelsDir(), "model");
    recover(platform::appPath(config.controlnetDir), "ControlNet");

    // What a cancelled or failed re-import left behind is only disk space once
    // the app has been closed (this controller is built once, at start).
    for (const std::string& dir : import_plan::removeStagingDirs(managedModelsDir()))
        Logger::info("Import: removed the unfinished re-import " + dir);
    for (const std::string& dir : import_plan::removeStagingDirs(platform::appPath(config.controlnetDir)))
        Logger::info("Import: removed the unfinished ControlNet import " + dir);

    return managedModelsDir() / "registry.json";
}

// ── Constructor ───────────────────────────────────────────────────────────────

MenuController::MenuController(AppConfig& config)
    : config_(config)
    , importer_(platform::executableDir() / "scripts", managedModelsDir(), localDataDir())
    , registry_(registryPathAfterCleanup(config))
{
    // A registry that cannot be read, or that is gone while model folders are
    // there: the finished exports are registered again (the unreadable file was
    // kept as `.corrupt` by the load). Otherwise the models would be on disk,
    // out of the list, and each would need its checkpoint imported again.
    {
        std::error_code ec;
        const std::filesystem::path path = managedModelsDir() / "registry.json";
        if (registry_.unreadable() || !std::filesystem::exists(path, ec)) {
            try {
                for (const std::string& id : registry_.rebuildFromFolders())
                    Logger::info("Import: the model list was lost; " + id
                                 + " is registered again from its folder");
                // Said, not guessed at: such a folder would be listed without
                // knowing that its export ended.
                for (const std::string& id : import_plan::foldersLeftOut(managedModelsDir()))
                    if (!registry_.exists(id))
                        Logger::warn("Import: the folder " + id + " is not registered again (its model.json "
                                     "is not whole: the export did not end, or the type is not SD 1.5 / SDXL); "
                                     "import its file again to list it");
            } catch (const std::exception& ex) {
                Logger::error(std::string("Import: the model list could not be rebuilt: ") + ex.what());
            }
        }
    }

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
    // Register on completion (once). First, before any action below: several
    // of them reset the importer, which would drop a just-finished import that
    // ended in the same frame as the click.
    if (importer_.getState() == ModelImporter::State::Done && !registeredThisRun_) {
        registeredThisRun_ = true;
        const std::string id = importer_.getModelId();
        const bool isControlNet = importer_.getInspectionResult().modelType
                                  == SafetensorsInfo::ModelType::ControlNet;
        if (isControlNet) {
            // Not a model of the registry: the generator screen sees the new
            // folder by itself (it watches the ControlNet folder).
            Logger::info("Imported ControlNet: " + id + " in "
                         + importer_.getOutputDir().string());
        } else if (!id.empty()) {
            // Always (re)write the entry: add() replaces by id, so a re-import
            // refreshes arch/path and bumps the registry mtime, which is what
            // makes the generator screen reload the model's capabilities.
            const SafetensorsInfo info = importer_.getInspectionResult();
            ImportedModel m;
            m.id       = id;
            m.name     = id;
            m.arch     = info.archArg();
            m.onnxPath = importer_.getOutputDir();
            try {
                registry_.add(m);
                Logger::info("Registered imported model: " + id);
            } catch (const std::exception& ex) {
                // Runs on the UI thread from the render path — never let a
                // registry write failure take the app down after a long export.
                Logger::error("Failed to register imported model '" + id + "': " + ex.what());
            }
        }
    }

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
        registeredThisRun_ = false;
        std::vector<std::string> registeredIds;
        for (const auto& m : registry_.list()) registeredIds.push_back(m.id);
        // Read at each import: the folder is a setting (config.json).
        importer_.setControlNetDir(platform::appPath(config_.controlnetDir));
        importer_.start(modal_.filePath, modal_.archArg(), std::move(registeredIds));
        return;
    }

    if (modal_.cancelRequested) {
        modal_.cancelRequested = false;
        importer_.cancel();
        return;
    }
}
