#include "MenuController.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../import/ImportPlan.hpp"
#include "../managers/Logger.hpp"
#include "../sd/SdPipeline.hpp"

#include <filesystem>

// ── File picker (single file, .safetensors) ───────────────────────────────────

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <commdlg.h>

static std::string browseForFile(const std::string& startDir) {
    char buf[MAX_PATH] = {};
    OPENFILENAMEA ofn{};
    ofn.lStructSize  = sizeof(ofn);
    ofn.lpstrFilter  = "Safetensors files\0*.safetensors\0All files\0*.*\0\0";
    ofn.lpstrFile    = buf;
    ofn.nMaxFile     = MAX_PATH;
    ofn.lpstrTitle   = "Select safetensors model";
    // OFN_NOCHANGEDIR: the dialog must not change the process working directory —
    // config.json / presets.json / outputDir are resolved relative to it.
    ofn.Flags        = OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;
    if (!startDir.empty()) ofn.lpstrInitialDir = startDir.c_str();
    std::string result;
    if (GetOpenFileNameA(&ofn)) result = buf;
    return result;
}
#else
static std::string browseForFile(const std::string& startDir) {
    std::string cmd = "zenity --file-selection"
                      " --title='Select safetensors model'"
                      " --file-filter='Safetensors files (*.safetensors) | *.safetensors'";
    if (!startDir.empty()) cmd += " --filename='" + startDir + "/'";
    cmd += " 2>/dev/null";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) return {};
    char tmp[4096] = {};
    std::string result;
    while (fgets(tmp, sizeof(tmp), pipe)) result += tmp;
    pclose(pipe);
    while (!result.empty() && (result.back() == '\n' || result.back() == '\r'))
        result.pop_back();
    return result;
}
#endif

// ── Executable directory ──────────────────────────────────────────────────────

std::filesystem::path MenuController::executableDir() {
#ifdef _WIN32
    char buf[MAX_PATH] = {};
    GetModuleFileNameA(nullptr, buf, MAX_PATH);
    return std::filesystem::path(buf).parent_path();
#else
    return std::filesystem::read_symlink("/proc/self/exe").parent_path();
#endif
}

std::filesystem::path MenuController::managedModelsDir() {
    return executableDir() / "models" / "imported";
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
    return executableDir();
}

// ── Start: what earlier imports left behind ───────────────────────────────────

std::filesystem::path MenuController::registryPathAfterCleanup(const AppConfig& config) {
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
    recover(config.controlnetDir, "ControlNet");

    // What a cancelled or failed re-import left behind is only disk space once
    // the app has been closed (this controller is built once, at start).
    for (const std::string& dir : import_plan::removeStagingDirs(managedModelsDir()))
        Logger::info("Import: removed the unfinished re-import " + dir);
    for (const std::string& dir : import_plan::removeStagingDirs(config.controlnetDir))
        Logger::info("Import: removed the unfinished ControlNet import " + dir);

    return managedModelsDir() / "registry.json";
}

// ── Constructor ───────────────────────────────────────────────────────────────

MenuController::MenuController(const AppConfig& config)
    : config_(config)
    , importer_(executableDir() / "scripts", managedModelsDir(), localDataDir())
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
        fileDialog_.start([startDir = modal_.filePath.empty()
                               ? std::string{}
                               : std::filesystem::path(modal_.filePath).parent_path().string()] {
            return browseForFile(startDir);
        });
        return;
    }
    if (const auto picked = fileDialog_.poll(); picked && !picked->empty()) {
        modal_.filePath = *picked;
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
        importer_.setControlNetDir(std::filesystem::absolute(config_.controlnetDir));
        importer_.start(modal_.filePath, modal_.archArg(), std::move(registeredIds));
        return;
    }

    if (modal_.cancelRequested) {
        modal_.cancelRequested = false;
        importer_.cancel();
        return;
    }
}
