#include "HeadlessTrain.hpp"

#include "HeadlessArgs.hpp"
#include "../config/AppConfig.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../import/ImportPlan.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../import/PythonEnvManager.hpp"
#include "../managers/Logger.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../platform/SystemMemory.hpp"
#include "../prompt/PromptTokenCount.hpp"
#include "../sd/ClipTokenizer.hpp"
#include "../sd/SdLoader.hpp"
#include "../train/LoraTrainer.hpp"
#include "../train/TrainChecks.hpp"
#include "../train/TrainDataset.hpp"
#include "../train/TrainHistory.hpp"
#include "../train/TrainScreen.hpp"
#include "../train/TrainSetup.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>

using namespace headless;

namespace {

namespace fs = std::filesystem;

train::Preset presetOf(std::string_view arg) {
    if (arg == "character") return train::Preset::Character;
    if (arg == "outfit") return train::Preset::OutfitOrObject;
    throw std::invalid_argument("--preset: character or outfit, not " + std::string(arg));
}

const char* required(int argc, char** argv, std::string_view key) {
    requireAtMostOnce(argc, argv, key, "a training has one");
    const char* value = argValue(argc, argv, key);
    if (!value || !*value) throw std::invalid_argument("--headless-train needs " + std::string(key));
    return value;
}

const char* phaseOf(LoraTrainer::State state) {
    using S = LoraTrainer::State;
    switch (state) {
    case S::Preparing: return "preparing";
    case S::Loading:   return "loading the model";
    case S::Caching:   return "encoding the captions and the images";
    case S::Training:  return "training";
    default:           return "";
    }
}

// The app's settings, as the window has them: the LoRA folder, the output
// folder and the original file named for a model. A training from here is
// the window's without the window, so its LoRA goes where the app lists it
// (QA pass 33: without them a run looked in the built-in folders and did
// not know a file chosen in the window). --config names another file; one
// that is named and cannot be read stops the run, where the app's own file
// missing is a first start: the built-in values. Nothing is written to it.
// --lora-dir comes before the settings' folder.
struct TrainFolders {
    fs::path  configPath;
    bool      configRead = false;
    AppConfig config;
    fs::path  loraDir;
};
std::optional<TrainFolders> readFolders(int argc, char** argv, const char* mode) {
    const fs::path& exeDir = platform::executableDir();
    std::error_code ec;
    requireAtMostOnce(argc, argv, "--config", "a run has one");
    requireAtMostOnce(argc, argv, "--lora-dir", "a run has one");
    const char* configArg   = argValue(argc, argv, "--config");
    const bool  configNamed = configArg && *configArg;
    TrainFolders f;
    f.configPath = configNamed ? fs::absolute(configArg) : fs::path(platform::appPath("config.json"));
    if (fs::exists(f.configPath, ec)) {
        std::optional<AppConfig> read = AppConfig::read(f.configPath.string());
        if (!read) {
            std::cerr << mode << ": the settings cannot be read (not a JSON object): " << f.configPath.string() << "\n";
            return std::nullopt;
        }
        f.config     = std::move(*read);
        f.configRead = true;
    } else if (configNamed) {
        std::cerr << mode << ": no such file: " << f.configPath.string() << "\n";
        return std::nullopt;
    }
    f.loraDir = platform::absoluteFrom(argValue(argc, argv, "--lora-dir", f.config.loraBaseDir.c_str()), exeDir);
    return f;
}

void printFolders(const TrainFolders& f) {
    std::cout << "Settings: " << (f.configRead ? f.configPath.string() : "none (" + f.configPath.string() + " is not there)") << "\n";
    std::cout << "LoRA folder: " << f.loraDir.string() << "\n";
}

void printRun(const train::RunEntry& run) {
    std::cout << run.name << "\n"
              << "    " << train::runStateLine(run) << ", " << train::sizeText(run.bytes) << "\n"
              << "    " << train::runFactsLine(run) << "\n";
    if (!run.record.dataset.empty()) std::cout << "    dataset: " << run.record.dataset << "\n";
}

} // namespace

int runHeadlessTrainList(int argc, char** argv) {
    const std::optional<TrainFolders> folders = readFolders(argc, argv, "headless-train-list");
    if (!folders) return 1;
    printFolders(*folders);
    requireAtMostOnce(argc, argv, "--dataset", "the list is of one dataset, or of all");
    const char* datasetArg = argValue(argc, argv, "--dataset");
    std::vector<train::RunEntry> runs = train::listRuns(folders->loraDir);
    if (datasetArg && *datasetArg) {
        const fs::path dataset = fs::absolute(datasetArg);
        std::cout << "Dataset: " << dataset.string() << "\n";
        train::RunGroups groups = train::groupRuns(std::move(runs), dataset);
        std::cout << "Trainings of this dataset: " << groups.ofDataset.size() << "\n";
        for (const train::RunEntry& run : groups.ofDataset) printRun(run);
        std::cout << "Other trainings in the LoRA folder (their dataset is not known): " << groups.unknown.size() << "\n";
        for (const train::RunEntry& run : groups.unknown) printRun(run);
    } else {
        std::cout << "Trainings: " << runs.size() << "\n";
        for (const train::RunEntry& run : runs) printRun(run);
    }
    std::cout << "headless-train-list OK\n";
    return 0;
}

int runHeadlessTrainDelete(int argc, char** argv) {
    requireAtMostOnce(argc, argv, "--headless-train-delete", "one training is removed at a time");
    const std::string name = argValue(argc, argv, "--headless-train-delete");
    const std::optional<TrainFolders> folders = readFolders(argc, argv, "headless-train-delete");
    if (!folders) return 1;
    printFolders(*folders);
    const train::RunRemoval what = hasFlag(argc, argv, "--keep-lora") ? train::RunRemoval::FilesOnly
                                                                      : train::RunRemoval::Everything;
    // Only a training: a LoRA of that name without a run's folder comes from
    // elsewhere and is not removed from here.
    std::error_code ec;
    const fs::path folder = train::epochsFolder(folders->loraDir, name);
    if (!train::validDatasetName(name) || !fs::is_directory(folder, ec)) {
        std::cout << "headless-train-delete FAILED: no training named \"" << name << "\" (no folder " << folder.string() << ")\n";
        return 1;
    }
    for (const fs::path& file : train::runFilesToRemove(folders->loraDir, name, what))
        std::cout << "Removes: " << file.string() << "\n";
    const train::RemovedRun removed = train::removeRun(folders->loraDir, name, what);
    for (const fs::path& file : removed.failed) std::cout << "NOT REMOVED: " << file.string() << "\n";
    std::cout << "Removed: " << removed.files << (removed.files == 1 ? " file, " : " files, ") << train::sizeText(removed.bytes) << "\n";
    if (what == train::RunRemoval::Everything && removed.folderLeft)
        std::cout << "The folder " << folder.string() << " is left: it holds files that are not the training's.\n";
    if (!removed.failed.empty()) {
        std::cout << "headless-train-delete FAILED: " << removed.failed.size() << " could not be removed\n";
        return 1;
    }
    std::cout << "headless-train-delete OK: " << name << (what == train::RunRemoval::FilesOnly ? " (its files; the LoRA of the list is kept)" : "") << "\n";
    return 0;
}

int runHeadlessTrain(int argc, char** argv) {
    // Absolute: the script is started from the scripts folder, where a path
    // counted from here would lead elsewhere. "Here" is the app's folder (the
    // app works from it), not the folder the command was typed in.
    const fs::path    dataset = fs::absolute(required(argc, argv, "--dataset"));
    const std::string modelId = required(argc, argv, "--model");
    const std::string name    = required(argc, argv, "--name");
    requireAtMostOnce(argc, argv, "--trigger", "a training has one");
    requireAtMostOnce(argc, argv, "--preset", "a training has one");
    const std::string trigger   = argValue(argc, argv, "--trigger", "");
    const train::Preset preset  = presetOf(argValue(argc, argv, "--preset", "character"));
    const bool        checkOnly = hasFlag(argc, argv, "--check-only");
    requireAtMostOnce(argc, argv, "--length", "a training has one");
    int length = 0;   // 0: the preset's
    if (const char* text = argValue(argc, argv, "--length")) {
        const std::string_view v(text);
        const auto [end, parsed] = std::from_chars(v.data(), v.data() + v.size(), length);
        if (parsed != std::errc{} || end != v.data() + v.size() || length < 1)
            throw std::invalid_argument("--length: a number of steps from 1, not " + std::string(v));
    }

    const fs::path& exeDir = platform::executableDir();
    const fs::path scripts = exeDir / "scripts";
    std::error_code ec;

    const std::optional<TrainFolders> folders = readFolders(argc, argv, "headless-train");
    if (!folders) return 1;
    const AppConfig& config     = folders->config;
    const fs::path&  loraDir    = folders->loraDir;
    const fs::path   outputDir  = platform::absoluteFrom(config.outputDir, exeDir);

    if (!fs::is_directory(dataset, ec)) {
        std::cerr << "headless-train: no such folder: " << dataset.string() << "\n";
        return 1;
    }

    // The model: one of the app's list, and the file it was imported from.
    const fs::path registryPath = sd::resourceDir() / "models" / "imported" / "registry.json";
    std::optional<ImportedModel> model;
    std::string known;
    try {
        const ImportedModelRegistry registry(registryPath);
        for (const ImportedModel& m : registry.list()) {
            known += (known.empty() ? "" : ", ") + m.id;
            if (m.id == modelId) model = m;
        }
    } catch (const std::exception& e) {
        std::cerr << "headless-train: the model list cannot be read (" << registryPath.string() << "): " << e.what() << "\n";
        return 1;
    }
    if (!model) {
        std::cerr << "headless-train: no model with the id " << modelId << " (the ids: "
                  << (known.empty() ? "none" : known) << ")\n";
        return 1;
    }

    train::SetupRequest setup;
    setup.dataset     = dataset;
    setup.settings    = {name, trigger, preset, length};
    setup.modelId     = model->id;
    setup.modelArch   = model->arch;
    setup.modelDir    = model->onnxPath;
    // The original file: the one --checkpoint names, else the one named for
    // the model in the window (the settings), else the one the import recorded
    // (a model imported before the record existed has none).
    requireAtMostOnce(argc, argv, "--checkpoint", "a training has one");
    const char* checkpointArg = argValue(argc, argv, "--checkpoint");
    if (checkpointArg && *checkpointArg) setup.checkpoint = fs::absolute(checkpointArg).string();
    else if (const auto named = config.trainCheckpoints.find(model->id); named != config.trainCheckpoints.end())
        setup.checkpoint = named->second;
    setup.loraDir     = loraDir;
    setup.outputDir   = outputDir;
    setup.scriptsDir  = scripts;
    setup.venvBaseDir = platform::localDataDir();
    // The app's own count of tokens, as under the prompt field.
    std::shared_ptr<ClipTokenizer> tokenizer;
    try {
        const fs::path models = sd::resourceDir() / "models";
        tokenizer = std::make_shared<ClipTokenizer>((models / "vocab.json").string(), (models / "merges.txt").string());
        setup.countTokens = [tokenizer](const std::string& text) { return prompt_tokens::count(*tokenizer, text); };
    } catch (const std::exception& e) {
        std::cout << "The caption lengths are not checked (no tokenizer: " << e.what() << ")\n";
    }
    // This run holds no model of its own: the card is read as it is.
    const train::CheckInput input = train::gatherCheckInput(setup);

    const train::CheckReport report = train::checkTraining(input);
    printFolders(*folders);
    std::cout << "Dataset: " << dataset.string() << "  (" << input.dataset.images.size() << " images, "
              << report.images.size() << " go into the training)\n";
    std::cout << "Model: " << model->id << " (" << model->arch << ")"
              << (input.checkpointPath.empty() ? "" : ", from " + input.checkpointPath) << "\n";
    std::cout << "Card: " << gpu::describe(input.card) << "\n";
    for (const train::Message& m : report.blockers) std::cout << "CANNOT START: " << m.text << "\n";
    for (const train::Message& m : report.warnings) std::cout << "WARNING: " << m.text << "\n";
    if (report.steps > 0)
        std::cout << "Steps: " << report.steps << ", " << report.timeText << "; each image is seen about "
                  << std::max(1L, std::lround(report.seenTimes)) << " times; " << report.files
                  << (report.files == 1 ? " file" : " files") << "\n";
    std::cout << std::flush;

    if (report.has(train::Finding::CheckpointMissing) && !(checkpointArg && *checkpointArg))
        std::cout << "(--checkpoint FILE names the model's original .safetensors file)\n";
    // A name that is taken: nobody is there to say yes, so the line says it.
    const bool refused = report.replaces() && !hasFlag(argc, argv, "--replace");
    if (refused)
        std::cout << "CANNOT START: The name \"" << name << "\" is taken, and nothing is replaced unless --replace is given.\n";
    if (!report.canStart() || refused) {
        std::cout << "headless-train FAILED: the checks do not pass\n";
        return 1;
    }
    if (checkOnly) {
        std::cout << "headless-train OK (checks only, nothing trained)\n";
        return 0;
    }

    const train::TrainRequest request = train::trainRequestOf(setup, input, report);

    LoraTrainer trainer(scripts, platform::localDataDir());
    trainer.start(request);
    LoraTrainer::State shown = LoraTrainer::State::Idle;
    int                shownStep = 0;
    std::size_t        shownFiles = 0;
    while (trainer.isRunning()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        const LoraTrainer::State state = trainer.state();
        if (state != shown && *phaseOf(state)) {
            std::cout << "Phase: " << phaseOf(state) << "\n" << std::flush;
            shown = state;
        }
        const int step = trainer.step(), total = trainer.total();
        if (total > 0 && (step / 50 > shownStep / 50 || (step == total && shownStep != total))) {
            std::cout << "Step " << step << " / " << total << "\n" << std::flush;
            shownStep = step;
        }
        const std::vector<std::string> saved = trainer.savedFiles();
        for (; shownFiles < saved.size(); ++shownFiles) std::cout << "Saved: " << saved[shownFiles] << "\n" << std::flush;
    }
    const std::vector<std::string> saved = trainer.savedFiles();
    for (; shownFiles < saved.size(); ++shownFiles) std::cout << "Saved: " << saved[shownFiles] << "\n";
    std::cout << "Log: " << trainer.logFile().string() << "\n";

    if (trainer.state() != LoraTrainer::State::Done) {
        Logger::error("headless-train failed: " + trainer.status());
        std::cout << "headless-train FAILED: " << trainer.status() << "\n";
        return 1;
    }
    std::cout << "headless-train OK: " << trainer.resultFile().string() << "\n";
    return 0;
}
