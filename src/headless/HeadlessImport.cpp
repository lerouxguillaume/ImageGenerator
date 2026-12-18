#include "HeadlessImport.hpp"

#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "Interrupt.hpp"
#include "../import/ModelImporter.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/ort/SdPipeline.hpp"

#include <chrono>
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <system_error>
#include <thread>

using namespace headless;

namespace {

using State = ModelImporter::State;

// The phases as the dialog names its steps; "" for the states that are not one.
const char* phaseOf(State s) {
    switch (s) {
        case State::Analyzing:       return "Analyze";
        case State::SettingUpPython: return "Python environment";
        case State::Exporting:       return "Convert";   // a ControlNet: its export to ONNX
        case State::Validating:      return "Validate";
        case State::Verifying:       return "Verify";
        default:                     return "";
    }
}

const char* statusOf(ModelImporter::VerifyCheck::Status s) {
    switch (s) {
        case ModelImporter::VerifyCheck::Status::Ok:   return "ok";
        case ModelImporter::VerifyCheck::Status::Warn: return "warning";
        case ModelImporter::VerifyCheck::Status::Fail: return "FAILED";
        case ModelImporter::VerifyCheck::Status::Skip: return "skipped";
    }
    return "";
}

} // namespace

int runImport(int argc, char** argv, sd::Pipeline& pipeline) {
    const std::filesystem::path file = operandOf(argc, argv);
    const Settings settings = readSettings(argc, argv);
    std::cout << settingsLine(settings) << "\n";

    // Built as window::ImportPage builds the window's.
    ModelImporter importer(platform::executableDir() / "scripts", model_store::modelsDir(),
                           platform::localDataDir());
    const std::filesystem::path controlnetDir = folderOf(argc, argv, "--controlnets-dir", settings.config.controlnetDir);
    importer.setControlNetDir(controlnetDir);
    // Nothing is loaded by this command; the guard is the window's, so that a
    // re-import replaces a model the same way wherever it was started.
    importer.setReplaceGuard(
        [&pipeline](const std::function<void()>& replace) { pipeline.withModelsReleased(replace); });

    // The file and the phases are in the log as on the console: an import's
    // log named neither (QA pass 35). The lines carry the command's name
    // (logTagOf), the one the importer's thread gives its own.
    Logger::info("Importing " + file.string());
    importer.start(file);
    State       shownPhase = State::Idle;
    std::string shownStatus;
    int         shownStep  = 0;
    bool        cancelSent = false;
    const auto  show = [&] {
        const State state = importer.getState();
        if (state != shownPhase && *phaseOf(state)) {
            Logger::info(std::string("Phase: ") + phaseOf(state));
            shownPhase = state;
        }
        int step = 0, total = 0;
        importer.getExportProgress(step, total);
        if (total > 0 && step != shownStep) {
            // In the log too, with its name: it says where an import's time
            // went without opening export.log (QA pass 35b).
            const std::string name = importer.getExportStepName();
            Logger::info("Export step " + std::to_string(step) + " / " + std::to_string(total)
                         + (name.empty() ? "" : ": " + name));
            shownStep = step;
        }
        if (const std::string status = importer.getStatusMsg(); !status.empty() && status != shownStatus) {
            std::cout << status << "\n";
            shownStatus = status;
        }
        std::cout << std::flush;
    };
    while (importer.isRunning()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        // Ctrl+C: cancelled as Cancel does in the dialog.
        if (stopAsked() && !cancelSent) {
            importer.cancel();
            cancelSent = true;
        }
        show();
    }
    show();
    // The run's thread has returned, and with it the store's import lock.
    importer.wait();

    for (const ModelImporter::VerifyCheck& c : importer.getVerifyChecks())
        std::cout << "Check " << c.name << ": " << statusOf(c.status)
                  << (c.detail.empty() ? "" : " (" + c.detail + ")") << "\n";
    if (stopAsked() || importer.getState() == State::Cancelled) {
        // The import has ended (its process too): what a stopped re-import
        // exported so far is removed now, not at the next start. A failure
        // keeps its folder: the export's log is in it.
        model_store::removeUnfinishedImports(model_store::modelsDir(), controlnetDir);
        return kStoppedExitCode;
    }
    // Only when an export wrote it (a file already exported has none to show),
    // and not after a stop: its folder has just been removed, and the line
    // named a file that was gone (QA pass 36, C3).
    std::error_code ec;
    if (const std::filesystem::path log = importer.getExportLogPath(); !log.empty() && std::filesystem::exists(log, ec))
        std::cout << "Export log: " << log.string() << "\n";
    if (importer.getState() != State::Done) {
        Logger::error("import failed: " + importer.getStatusMsg());
        std::cout << "import FAILED: " << importer.getStatusMsg() << "\n";
        return 1;
    }
    std::cout << "import OK: " << importer.getModelId() << " in " << importer.getOutputDir().string() << "\n";
    return 0;
}
