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
#include "../train/TrainImageFacts.hpp"

#include <charconv>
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

bool sameFolder(const fs::path& a, const fs::path& b) {
    std::error_code ec;
    return fs::equivalent(a, b, ec) && !ec;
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

} // namespace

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
    requireAtMostOnce(argc, argv, "--max-steps", "a training has one");
    int maxSteps = 0;
    if (const char* text = argValue(argc, argv, "--max-steps")) {
        const std::string_view v(text);
        const auto [end, parsed] = std::from_chars(v.data(), v.data() + v.size(), maxSteps);
        if (parsed != std::errc{} || end != v.data() + v.size() || maxSteps < 1)
            throw std::invalid_argument("--max-steps: a number of steps from 1, not " + std::string(v));
    }

    const fs::path exeDir  = platform::executableDir();
    const fs::path scripts = exeDir / "scripts";
    const fs::path loraDir = platform::absoluteFrom(argValue(argc, argv, "--lora-dir", AppConfig{}.loraBaseDir.c_str()), exeDir);
    const fs::path outputDir = platform::absoluteFrom(AppConfig{}.outputDir, exeDir);

    std::error_code ec;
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

    train::CheckInput input;
    input.dataset           = train::readDataset(dataset);
    for (const train::DatasetImage& image : input.dataset.images) input.facts.push_back(train::readImageFacts(image.file));
    input.settings          = {name, trigger, preset};
    input.modelType         = model->arch == "sdxl" ? ModelType::SDXL : ModelType::SD15;
    if (const auto source = import_plan::readFingerprint(model->onnxPath)) {
        input.checkpointPath  = source->path;
        input.checkpointFound = !source->path.empty() && fs::is_regular_file(source->path, ec);
    }
    const PythonEnvManager env(platform::localDataDir(), scripts / "requirements_import.txt");
    input.cudaPackages          = env.wantedState() == pyenv::State::Cuda && env.isReady();
    input.datasetIsOutputFolder = sameFolder(dataset, outputDir);
    input.loraExists            = fs::exists(train::loraFile(loraDir, name), ec);
    input.card                  = gpu::readGpuMemory();   // this run holds no model of its own
    input.systemFreeMb          = platform::availableSystemMemoryMb();
    {
        // The LoRA folder's disk, read from the nearest folder that is there:
        // the checks make nothing.
        fs::path there = loraDir;
        while (!there.empty() && !fs::exists(there, ec) && there != there.parent_path()) there = there.parent_path();
        const fs::space_info space = fs::space(there, ec);
        if (!ec) input.diskFreeMb = static_cast<std::int64_t>(space.available / (1024ull * 1024ull));
    }
    // The app's own count of tokens, as under the prompt field.
    std::shared_ptr<ClipTokenizer> tokenizer;
    try {
        const fs::path models = sd::resourceDir() / "models";
        tokenizer = std::make_shared<ClipTokenizer>((models / "vocab.json").string(), (models / "merges.txt").string());
        input.countTokens = [tokenizer](const std::string& text) { return prompt_tokens::count(*tokenizer, text); };
    } catch (const std::exception& e) {
        std::cout << "The caption lengths are not checked (no tokenizer: " << e.what() << ")\n";
    }

    const train::CheckReport report = train::checkTraining(input);
    std::cout << "Dataset: " << dataset.string() << "  (" << input.dataset.images.size() << " images, "
              << report.images.size() << " go into the training)\n";
    std::cout << "Model: " << model->id << " (" << model->arch << ")"
              << (input.checkpointPath.empty() ? "" : ", from " + input.checkpointPath) << "\n";
    std::cout << "Card: " << gpu::describe(input.card) << "\n";
    for (const train::Message& m : report.blockers) std::cout << "CANNOT START: " << m.text << "\n";
    for (const train::Message& m : report.warnings) std::cout << "WARNING: " << m.text << "\n";
    if (report.steps > 0 && maxSteps > 0 && maxSteps < report.steps)
        std::cout << "Steps: " << maxSteps << " of " << report.steps << " (cut short by --max-steps), "
                  << train::aboutDuration(maxSteps * train::kSecondsPerStep + train::kSecondsAround) << "\n";
    else if (report.steps > 0)
        std::cout << "Steps: " << report.steps << ", " << report.timeText << "\n";
    std::cout << std::flush;

    if (!report.canStart()) {
        std::cout << "headless-train FAILED: the checks do not pass\n";
        return 1;
    }
    if (checkOnly) {
        std::cout << "headless-train OK (checks only, nothing trained)\n";
        return 0;
    }

    train::TrainRequest request;
    request.checkpoint    = input.checkpointPath;
    request.datasetFolder = dataset;
    request.images        = report.images;
    request.loraDir       = loraDir;
    request.settings      = input.settings;
    request.maxSteps      = maxSteps;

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
