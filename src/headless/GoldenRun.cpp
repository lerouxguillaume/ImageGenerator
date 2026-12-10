#include "GoldenRun.hpp"
#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "HeadlessArgs.hpp"
#include "HeadlessTrain.hpp"
#include "../config/AppConfig.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/RecordHistory.hpp"
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../import/PythonEnvManager.hpp"
#include "../job/GenerationJobBuilder.hpp"
#include "../platform/ExecutablePath.hpp"
#include "../sd/ort/ControlImage.hpp"
#include "../sd/ort/Detailer.hpp"
#include "../sd/ort/PoseDetector.hpp"
#include "../sd/core/RecordParams.hpp"
#include "../sd/core/SdNoise.hpp"   // randomSeed(): the seed of a run that gives none
#include "../sd/core/SdModelConfig.hpp"   // loadModelConfig(): the model type a prompt is compiled for
#include "../sd/ort/DepthDetector.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../detect/PoseDrawing.hpp"
#include "../detect/PoseJson.hpp"
#include "../sd/ort/SdLoader.hpp"
#include "../sd/ort/SdPipeline.hpp"
#include "../sd/ort/Upscaler.hpp"
#include "../sheet/ContactSheet.hpp"
#include "../recolour/RecolourFile.hpp"
#include "../upscale/UpscalePlan.hpp"
#include "../managers/Logger.hpp"
#include "../prompt/PromptBoosters.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptParser.hpp"
#include "BuildInfo.hpp"   // generated: cmake/BuildInfo.cmake

#include <atomic>
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <vector>
#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>

namespace headless {
namespace {

// The folder the command was typed in (main() has moved to the app's since).
std::filesystem::path g_launchDir;

// ── Ctrl+C ───────────────────────────────────────────────────────────────────
// Before, nothing caught it: the process died without a word, in the middle
// of whatever it was writing. Now the first one asks the command to stop as
// Cancel does in the window (g_stop: a generation, an upscale, a sequence, a
// training), and a second one, or ten seconds without an end, ends the process
// at once. A command that has no way to stop midway (detail, and the short
// ones) is ended at the first. Either way the command says "stopped" and the
// exit code is kStoppedExitCode. The handler only counts: the rest is done by
// a thread (InterruptWatch), since almost nothing is allowed in a handler.
volatile std::sig_atomic_t g_interrupts = 0;
std::stop_source           g_stop;

extern "C" void onInterrupt(int sig) {
    g_interrupts = g_interrupts + 1;
    std::signal(sig, onInterrupt);   // Windows takes the handler off at each signal
}

class InterruptWatch {
public:
    InterruptWatch(std::string command, bool canStop)
        : thread_([command = std::move(command), canStop](const std::stop_token& done) {
              using Clock = std::chrono::steady_clock;
              bool              asked = false;
              Clock::time_point since;
              while (!done.stop_requested()) {
                  const int n = g_interrupts;
                  if (n >= 1 && !asked) {
                      asked = true;
                      since = Clock::now();
                      if (canStop) {
                          std::cerr << command << ": stopping (Ctrl+C again ends it at once)\n";
                          g_stop.request_stop();
                      }
                  }
                  if (asked && (!canStop || n >= 2 || Clock::now() - since > std::chrono::seconds(10))) {
                      Logger::info(command + ": stopped (ended at once)");
                      std::cerr << command << ": stopped\n";
                      std::_Exit(kStoppedExitCode);
                  }
                  std::this_thread::sleep_for(std::chrono::milliseconds(50));
              }
          }) {}

private:
    std::jthread thread_;
};

// `image_generator --version`: the commit the binary was built from ("-dirty"
// when files were changed and not committed), its day, and the kind of build.
// The project has no version number: the commit is what tells two builds apart.
std::string versionText() {
#if defined(USE_CUDA)
    const char* kind = "CUDA";
#elif defined(USE_DML)
    const char* kind = "DirectML";
#else
    const char* kind = "CPU";
#endif
#if defined(_WIN32)
    const char* system = "Windows";
#elif defined(__APPLE__)
    const char* system = "macOS";
#else
    const char* system = "Linux";
#endif
    const std::string date = BUILD_COMMIT_DATE;
    return std::string("image_generator ") + BUILD_COMMIT + (date.empty() ? "" : " (" + date + ")") + ", "
         + system + ", " + kind + " build, ONNX Runtime " + OrtGetApiBase()->GetVersionString() + "\n";
}

// Run one synchronous generation. When `cancelAt` is set, a watcher thread
// requests cancellation once the pipeline's cumulative step counter reaches it —
// exercising the exact SetTerminate() cancel path the GUI uses. Returns false on
// a genuine error (cancellation is NOT an error: the pipeline swallows it).
// `progress` and `stage`, when given, are the pipeline's step counter and
// stage, read by the caller (sequence times the passes with them).
bool runOne(const std::string& prompt, const std::string& neg, const std::string& out,
            const GenerationParams& params, const std::string& model,
            std::optional<int> cancelAt,
            std::atomic<int>* progress = nullptr, std::atomic<GenerationStage>* stage = nullptr) {
    std::atomic<int> localStep{0};
    std::atomic<int>& progressStep = progress ? *progress : localStep;
    std::stop_source src;
    // Ctrl+C stops the run as Cancel does in the window.
    const std::stop_callback onCtrlC(g_stop.get_token(), [&src] { src.request_stop(); });
    std::jthread watcher;
    if (cancelAt) {
        watcher = std::jthread([&progressStep, &src, n = *cancelAt](std::stop_token wt) {
            while (!wt.stop_requested()) {
                if (progressStep.load() >= n) { src.request_stop(); return; }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        });
    }

    bool ok = true;
    try {
        sd::runPipeline(prompt, neg, out, params, model,
                        &progressStep, nullptr, src.get_token(), stage);
    } catch (const std::exception& e) {
        Logger::error(std::string("generate failed: ") + e.what());
        std::cerr << "generate failed: " << e.what() << "\n";
        ok = false;
    }
    if (watcher.joinable()) { watcher.request_stop(); watcher.join(); }
    return ok;
}

// The file a command reads and the one it writes have the same names in
// every command: --in and --out.
const char* inputArg(int argc, char** argv, const char* def = nullptr) {
    return argValue(argc, argv, "--in", def);
}
const char* outputArg(int argc, char** argv, const char* def = nullptr) {
    return argValue(argc, argv, "--out", def);
}

// upscale --in FILE --out FILE [--upscalers-dir DIR] [--upscaler ID]
// [--scale N]: one image through an upscaler, to check the upscaler without the
// window. --scale under the model's own (2 with a x4 model) shrinks the result.
int runUpscale(int argc, char** argv) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    const char* id  = argValue(argc, argv, "--upscaler", "");
    if (!*in || !*out)
        throw std::invalid_argument("upscale needs --in and --out");
    const Settings settings = readSettings(argc, argv);
    Logger::info(settingsLine(settings));
    const std::string dir = folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir).string();

    // Without --upscaler: the one chosen in the window, as a click on Upscale uses.
    const auto list = upscale::scan(dir);
    const upscale::UpscalerInfo* chosen = upscale::select(list, *id ? id : settings.config.upscalerId);
    if (!chosen) throw std::invalid_argument("no upscaler (.onnx) in " + dir);
    if (*id && chosen->id != id) throw std::invalid_argument(std::string("no upscaler with id ") + id);
    int scale = chosen->scale;
    if (auto v = argValue(argc, argv, "--scale")) scale = intOf("--scale", v);
    if (scale < 1 || scale > chosen->scale)
        throw std::invalid_argument("--scale must be between 1 and the upscaler's own scale");

    try {
        if (!sd::upscaleFile(in, out, *chosen, scale, {}, g_stop.get_token())) return kStoppedExitCode;
    } catch (const std::exception& e) {
        Logger::error(std::string("upscale failed: ") + e.what());
        std::cerr << "upscale failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "upscale OK: " << out << "\n";
    return 0;
}

// sheet --in FILE FILE ... --out FILE [--cell-size N]: the images side by
// side in one, to compare them. No model.
int runSheet(int argc, char** argv) {
    const std::vector<std::string> in = argValues(argc, argv, {"--in"});
    const char* out = outputArg(argc, argv, "");
    if (in.size() < 2 || !*out)
        throw std::invalid_argument("sheet needs --in with two images or more, and --out");
    int cell = sheet::kDefaultCell;
    if (auto v = argValue(argc, argv, "--cell-size")) cell = intOf("--cell-size", v);
    if (cell < sheet::kMinCell || cell > sheet::kMaxCell)
        throw std::invalid_argument("--cell-size must be between " + std::to_string(sheet::kMinCell) + " and "
                                    + std::to_string(sheet::kMaxCell));
    try {
        sheet::writeSheet(in, out, cell);
    } catch (const std::exception& e) {
        Logger::error(std::string("sheet failed: ") + e.what());
        std::cerr << "sheet failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "sheet OK: " << out << "  (" << in.size() << " images)\n";
    return 0;
}

// recolour --in FILE --mask FILE --colour RRGGBB --out FILE
// [--mask-feather N]: the white area of the mask takes that colour and keeps
// its lighting. No model.
int runRecolour(int argc, char** argv) {
    recolour::Request request;
    request.sourcePath = inputArg(argc, argv, "");
    request.outputPath = outputArg(argc, argv, "");
    request.maskPath   = argValue(argc, argv, "--mask", "");
    const char* colour = argValue(argc, argv, "--colour", "");
    if (request.sourcePath.empty() || request.outputPath.empty() || request.maskPath.empty() || !*colour)
        throw std::invalid_argument("recolour needs --in, --mask, --colour RRGGBB and --out");
    const auto parsed = inpaint::colourFromHex(colour);
    if (!parsed) throw std::invalid_argument(std::string("--colour: six hex digits (RRGGBB), not ") + colour);
    request.colour = *parsed;
    if (auto v = argValue(argc, argv, "--mask-feather")) request.feather = maskFeatherOf(v);
    try {
        recolour::recolourFile(request);
    } catch (const std::exception& e) {
        Logger::error(std::string("recolour failed: ") + e.what());
        std::cerr << "recolour failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "recolour OK: " << request.outputPath << "\n";
    return 0;
}

// info FILE [--chain]: the generation data of an image as the Info column
// shows it. --chain: the images it was made from, back
// to the first, read in the image's folder.
int runInfo(int argc, char** argv) {
    const char* in = operandOf(argc, argv);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(in, ec)) {
        std::cerr << "info: no such file: " << in << "\n";
        return 1;
    }
    const auto record = gallery::readAnyRecord(in);
    if (!record) {
        std::cout << "No generation data in " << in << "\n";
    } else {
        // The model is not looked for: nothing here says "not installed".
        for (const auto& row : gallery::summarize(*record, true))
            std::cout << row.label << (row.block ? "\n  " : "  ") << row.value << "\n";
    }
    if (hasFlag(argc, argv, "--chain")) {
        std::cout << "HISTORY\n";
        for (const auto& step : gallery::history(std::filesystem::path(in)))
            std::cout << "  " << step.file << "  " << step.what << "\n";
    }
    return 0;
}

// python-env light|cuda: brings the Python environment of the import
// to that state, as the import itself would at its next run, and says what it
// was and what it is (docs/import.md). The CUDA state is for
// Windows with an NVIDIA card: nothing else was tried.
int runPythonEnv(int argc, char** argv) {
    const pyenv::State wanted = pythonEnvStateOf(operandOf(argc, argv));
    if (wanted == pyenv::State::Cuda) {
        if (!pyenv::cudaStateOffered(true)) {
            std::cerr << "python-env: the CUDA state is for Windows only\n";
            return 1;
        }
        if (!pyenv::cudaStateOffered(gpu::readGpuMemory().detected)) {
            std::cerr << "python-env: the CUDA state needs an NVIDIA card, and none is detected\n";
            return 1;
        }
    }

    PythonEnvManager env(platform::localDataDir(),
                         platform::executableDir() / "scripts" / "requirements_import.txt");
    const auto name = [](const std::optional<pyenv::State>& s) {
        return s ? std::string(pyenv::stateId(*s)) : std::string("none");
    };
    std::cout << "Python environment: " << name(env.installedState()) << " installed, "
              << name(env.wantedState()) << " wanted\n";
    if (!env.setWantedState(wanted)) {
        std::cerr << "python-env: could not write the wanted state\n";
        return 1;
    }
    const bool ok = env.setup([](const std::string& line) { std::cout << line << "\n" << std::flush; });
    std::cout << "python-env " << (ok ? "OK: " : "FAILED: ") << name(env.installedState())
              << " installed, " << name(env.wantedState()) << " wanted\n";
    return ok ? 0 : 1;
}

// canny --in FILE --out FILE [--width W --height H] [--canny-low N --canny-high N]:
// the edges of a photo as a canny ControlNet reads them, to look at them
// without a generation. Without a size: the photo's own.
int runCanny(int argc, char** argv) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    if (!*in || !*out)
        throw std::invalid_argument("canny needs --in and --out");
    const cv::Mat photo = cv::imread(in, cv::IMREAD_COLOR);
    if (photo.empty()) throw std::invalid_argument(std::string("could not read ") + in);
    int w = photo.cols, h = photo.rows, low = sd::kCannyLow, high = sd::kCannyHigh;
    if (auto v = argValue(argc, argv, "--width"))  w    = intOf("--width", v, 1);
    if (auto v = argValue(argc, argv, "--height")) h    = intOf("--height", v, 1);
    if (auto v = argValue(argc, argv, "--canny-low"))  low  = intOf("--canny-low", v);
    if (auto v = argValue(argc, argv, "--canny-high")) high = intOf("--canny-high", v);
    if (!cv::imwrite(out, sd::cannyEdges(photo, w, h, low, high)))
        throw std::invalid_argument(std::string("could not write ") + out);
    std::cout << "canny OK: " << out << "\n";
    return 0;
}

// detect --in FILE --out FILE [--task pose|depth] [--detector ID]
// [--detectors-dir DIR] [--width W --height H] [--json FILE] [--hands] [--face]:
// what a detector finds in an image, drawn as a ControlNet reads it, to look at
// it without a generation: the pose of the people (the default task), or the
// depth. --json (pose) also writes the joints. Without a size: the image's own.
int runDetect(int argc, char** argv) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    if (!*in || !*out)
        throw std::invalid_argument("detect needs --in and --out");
    const Settings settings = readSettings(argc, argv);
    Logger::info(settingsLine(settings));
    const std::string dir = folderOf(argc, argv, "--detectors-dir", settings.config.detectorDir).string();
    const char* id       = argValue(argc, argv, "--detector");
    const char* taskArg  = argValue(argc, argv, "--task");
    detect::Task task = detect::Task::Pose;
    if (taskArg) {
        if (std::string(taskArg) == detect::taskName(detect::Task::Depth)) task = detect::Task::Depth;
        else if (std::string(taskArg) != detect::taskName(detect::Task::Pose))
            throw std::invalid_argument(std::string("--task is pose or depth, not ") + taskArg);
    }
    const detect::Catalog catalog = detect::scan(dir);
    for (const detect::Rejected& r : catalog.rejected)
        std::cerr << "detector not usable: " << r.reason << "\n";
    // A detector named without a task: the task is the detector's.
    if (id && !taskArg)
        for (const detect::DetectorInfo& d : catalog.detectors)
            if (d.id == id) task = d.task;
    const std::string what = detect::taskName(task);
    const detect::DetectorInfo* detector = detect::select(catalog.detectors, task, id ? id : "");
    if (!detector) throw std::invalid_argument("no " + what + " detector in " + dir);
    if (id && detector->id != id) throw std::invalid_argument("no " + what + " detector named " + id);

    const cv::Mat image = cv::imread(in, cv::IMREAD_COLOR);
    if (image.empty()) throw std::invalid_argument(std::string("could not read ") + in);
    int w = image.cols, h = image.rows;
    if (auto v = argValue(argc, argv, "--width"))  w = intOf("--width", v, 1);
    if (auto v = argValue(argc, argv, "--height")) h = intOf("--height", v, 1);

    if (task == detect::Task::Depth) {
        const detect::DepthMap depth = sd::detectDepth(image, *detector);
        if (!cv::imwrite(out, sd::drawDepth(depth, w, h)))
            throw std::invalid_argument(std::string("could not write ") + out);
        std::cout << "detect OK: " << out << "  (" << detector->id << ", depth estimated at "
                  << depth.width << "x" << depth.height << ")\n";
        return 0;
    }

    const detect::Pose pose = sd::detectPose(image, *detector);
    detect::DrawOptions options;
    options.hands = hasFlag(argc, argv, "--hands");
    options.face  = hasFlag(argc, argv, "--face");
    if (!cv::imwrite(out, sd::drawPose(detect::layoutPose(pose, w, h, options), w, h)))
        throw std::invalid_argument(std::string("could not write ") + out);
    if (const char* jsonPath = argValue(argc, argv, "--json")) {
        std::ofstream file(jsonPath, std::ios::binary);
        file << detect::poseToJson(pose).dump(1) << "\n";
        if (!file) throw std::invalid_argument(std::string("could not write ") + jsonPath);
    }

    std::size_t seen = 0;
    for (const detect::Person& p : pose.people)
        for (const detect::Keypoint& k : p.body) seen += detect::visible(k) ? 1 : 0;
    std::cout << "detect OK: " << out << "  (" << detector->id << ", "
              << (pose.personFound ? std::to_string(pose.people.size()) + " person(s)"
                                   : std::string("no person found, whole image read as one"))
              << ", " << seen << " of " << pose.people.size() * detect::kBodyPoints << " body joints seen)\n";
    return 0;
}

// --from-image FILE: the generation data of an image made by the app, or
// the "parameters" text of another tool (otherTool set).
gallery::GenerationRecord readRecord(const char* file) {
    std::optional<gallery::GenerationRecord> record = gallery::readAnyRecord(std::filesystem::path(file));
    if (!record)
        throw std::invalid_argument(std::string("--from-image: no generation data in ") + file);
    return *record;
}

// The folder of the model an image was made with: the record has its id only.
// An imported model is found in the registry; an image of a run with
// --model-dir has the name of that folder as id, looked for next to the
// imported ones.
std::string modelFolderOf(const gallery::GenerationRecord& record) {
    namespace fs = std::filesystem;
    const fs::path imported = sd::resourceDir() / "models" / "imported";
    try {
        const ImportedModelRegistry registry(imported / "registry.json");
        for (const auto& m : registry.list())
            if (m.id == record.modelId) return m.onnxPath.string();
    } catch (const std::exception&) {   // NOLINT(bugprone-empty-catch)
        // no registry, or not readable: the folder is looked for below
    }
    std::error_code ec;
    if (!record.modelId.empty() && fs::is_directory(imported / record.modelId, ec))
        return (imported / record.modelId).string();
    throw std::invalid_argument("the model of the image (" + record.modelId
                                + ") is not installed: give --model or --model-dir");
}

// The model a command line names: --model ID, one of the app's list, or
// --model-dir DIR, a folder that need not be in it (its name then stands in
// for the id and the display name). Nothing when neither is given.
struct ModelChoice {
    std::string dir, id, name;
};
std::optional<ModelChoice> modelChoice(int argc, char** argv) {
    namespace fs = std::filesystem;
    requireAtMostOnce(argc, argv, "--model", "a run has one model");
    requireAtMostOnce(argc, argv, "--model-dir", "a run has one model");
    const char* id  = argValue(argc, argv, "--model");
    const char* dir = argValue(argc, argv, "--model-dir");
    if (id && dir) throw std::invalid_argument("--model and --model-dir both name the model: give one of them");
    if (dir) {
        const std::string folder = fs::path(dir).filename().string();
        return ModelChoice{dir, folder, folder};
    }
    if (!id) return std::nullopt;
    const fs::path registryPath = sd::resourceDir() / "models" / "imported" / "registry.json";
    std::string known;
    try {
        const ImportedModelRegistry registry(registryPath);
        for (const auto& m : registry.list()) {
            if (m.id == id) return ModelChoice{m.onnxPath.string(), m.id, m.name.empty() ? m.id : m.name};
            known += (known.empty() ? "" : ", ") + m.id;
        }
    } catch (const std::exception& e) {
        throw std::invalid_argument("--model: the model list cannot be read (" + registryPath.string()
                                    + "): " + e.what());
    }
    throw std::invalid_argument(std::string("--model: no model with the id ") + id + " (the ids: "
                                + (known.empty() ? "none" : known)
                                + "); a folder that is not in the list is given with --model-dir");
}

// --lora NAME (a file of the LoRA folder) or --lora-file FILE, with
// --lora-scale S: one LoRA, applied as given (a command does not consult the
// model's lora_compatible capability the way the GUI does). Without either,
// the LoRAs of `record`: it has the file names, looked for in the LoRA folder.
// One that is missing stops the run: without it the image would be another one.
// A file given by its path meets the rules of the LoRA list (lora_catalog::refusal):
// a checkpoint or a file over 2 GB would be read whole into memory as float32.
void addLoras(int argc, char** argv, const std::optional<gallery::GenerationRecord>& record,
              const std::filesystem::path& lorasDir, GenerationParams& p) {
    requireOneOf(argc, argv, "--lora", "--lora-file");
    requireAtMostOnce(argc, argv, "--lora-scale", "a run takes one LoRA");
    const char* name = argValue(argc, argv, "--lora");
    const char* file = argValue(argc, argv, "--lora-file");
    if (name || file) {
        LoraEntry lora;
        if (file) {
            if (const std::string why = lora_catalog::refusal(file); !why.empty())
                throw std::invalid_argument(std::string("--lora-file ") + file + ": " + why);
        }
        lora.path = name ? loraNamed(lorasDir, name) : std::string(file);
        if (auto s = argValue(argc, argv, "--lora-scale")) lora.scale = floatOf("--lora-scale", s);
        p.loras.push_back(std::move(lora));
    } else if (record && !record->loras.empty()) {
        for (const auto& l : record->loras) {
            const std::string why = lora_catalog::refusal(lorasDir / l.file);
            // Another tool's LoRA is a name it gave the file: the image is not
            // made again whatever is done, so one that is not here is said and left.
            if (why == lora_catalog::kNotFound && record->otherTool.enabled) {
                std::cerr << "from-image: the image's LoRA " << l.file << " is not in " << lorasDir.string()
                          << ": left out\n";
                continue;
            }
            if (why == lora_catalog::kNotFound)
                throw std::invalid_argument("LoRA " + l.file + " of the image not found in "
                                            + lorasDir.string() + " (give --loras-dir, or --lora-file)");
            if (!why.empty())
                throw std::invalid_argument("LoRA " + l.file + " of the image: " + why);
            p.loras.push_back({(lorasDir / l.file).string(), l.scale});
        }
    }
}

// What a run without the image's own settings starts from: the steps and the
// CFG scale the settings have for the model, and its quality boosters added
// to the prompt, all as the window does (AppConfig, PromptBoosters.hpp). A
// flag wins over each. `notes` gets what was taken, for the log.
void applyModelSettings(int argc, char** argv, const Settings& settings, const std::string& modelId,
                        GenerationParams& p, std::vector<std::string>& notes) {
    if (!hasFlag(argc, argv, "--steps")) {
        p.numSteps = settings.config.stepsFor(modelId);
        notes.push_back("steps " + std::to_string(p.numSteps));
    }
    if (!hasFlag(argc, argv, "--guidance")) {
        p.guidanceScale = settings.config.guidanceFor(modelId);
        char text[32];
        std::snprintf(text, sizeof text, "guidance %g", static_cast<double>(p.guidanceScale));
        notes.emplace_back(text);
    }
}

// The model's quality boosters of the settings, added to --prompt as the
// window adds them; none with --no-boosters.
std::vector<std::string> boostersOf(int argc, char** argv, const Settings& settings, const std::string& modelId) {
    const ModelDefaults* defaults = settings.config.modelDefaults(modelId);
    return defaults && !hasFlag(argc, argv, "--no-boosters") ? defaults->qualityBoosters
                                                             : std::vector<std::string>{};
}

// The boosters added to --prompt, in the log's "Defaults" line.
void noteBoosters(const std::vector<std::string>& added, std::vector<std::string>& notes) {
    std::string list;
    for (const std::string& b : added) list += (list.empty() ? "" : ", ") + b;
    if (!list.empty()) notes.push_back("added to the prompt: " + list + " (--no-boosters leaves them out)");
}

// The prompts of detail (commandPrompts, HeadlessArgs.hpp): --prompt with the
// model's quality boosters, --neg, or the image's own strings. The model's
// type is read from its model.json only when --prompt is compiled.
CommandPrompts runPrompts(int argc, char** argv, const Settings& settings, const std::string& modelId,
                          const std::string& modelDir, const gallery::GenerationRecord* record,
                          std::vector<std::string>& notes) {
    const char* promptArg = argValue(argc, argv, "--prompt");
    const char* negArg    = argValue(argc, argv, "--neg");
    const ModelType type = promptArg ? sd::loadModelConfig(modelDir).type : ModelType::SD15;
    CommandPrompts prompts = commandPrompts(promptArg, negArg, boostersOf(argc, argv, settings, modelId), type, record);
    noteBoosters(prompts.added, notes);
    return prompts;
}

// The line of the log that says what a run was not given and took from the
// settings (the built-in values without a settings file).
std::string notesLine(const std::vector<std::string>& notes) {
    std::string line;
    for (const std::string& n : notes) line += (line.empty() ? "Defaults: " : "; ") + n;
    return line;
}

// detail --in FILE --out FILE: the faces of an image redrawn one by
// one at the model's size and laid back.
// The model, the prompts, the steps, the sampler, the guidance, the seed and
// the LoRAs are those recorded in the image when it has generation data; each
// can be given and then wins: --model (or --model-dir), --prompt, --neg, --steps, --sampler,
// --schedule, --guidance, --seed, --lora or --lora-file (--lora-scale). An image
// without data needs --model and --prompt.
// --strength S (0.5): of each redraw. --hands: the hands too. --no-faces.
// --max-regions N: no more than N regions. --detector ID, --detectors-dir DIR: the pose
// detector that finds them. --boxes FILE: also writes the image with what was
// found drawn on it; with --boxes-only nothing else is done (no model loaded).
// Exit code 2, and no file, when nothing was redrawn (no face found, or all
// large enough already).
int runDetail(int argc, char** argv) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    if (!*in || !*out)
        throw std::invalid_argument("detail needs --in and --out");

    std::optional<gallery::GenerationRecord> record;
    if (const auto text = gallery::readPngText(std::filesystem::path(in), gallery::kRecordKeyword))
        record = gallery::recordFromJson(*text);

    const std::optional<ModelChoice> modelArg = modelChoice(argc, argv);
    const char* promptArg = argValue(argc, argv, "--prompt");
    if (!record && (!modelArg || !promptArg))
        throw std::invalid_argument(std::string("detail: no generation data in ") + in
                                    + ": give --model (or --model-dir) and --prompt");

    sd::DetailRequest request;
    request.sourcePath     = in;
    request.outputPath     = out;
    // Checked above: without a record, both --model and --prompt are given.
    // NOLINTBEGIN(bugprone-unchecked-optional-access)
    request.modelDir       = modelArg  ? modelArg->dir : modelFolderOf(*record);
    const std::string modelId = modelArg ? modelArg->id
                                         : std::filesystem::path(request.modelDir).filename().string();
    const Settings settings = readSettings(argc, argv);
    Logger::info(settingsLine(settings));
    // NOLINTEND(bugprone-unchecked-optional-access)
    std::vector<std::string> notes;
    CommandPrompts prompts = runPrompts(argc, argv, settings, modelId, request.modelDir,
                                        record ? &*record : nullptr, notes);
    request.prompt         = std::move(prompts.positive);
    request.negativePrompt = std::move(prompts.negative);

    GenerationParams& p = request.params;
    if (record) {
        sd::applyRecord(*record, p);
    } else {
        p.seed = 0;   // a run that can be made again
        applyModelSettings(argc, argv, settings, modelId, p, notes);
    }
    if (auto v = argValue(argc, argv, "--seed"))
        p.seed = resolveSeed(v, record ? std::optional<std::int64_t>(record->seed) : std::nullopt);
    if (auto v = argValue(argc, argv, "--steps"))       p.numSteps      = intOf("--steps", v, 1);
    if (auto v = argValue(argc, argv, "--sampler"))     p.sampler       = samplerOf(v);
    if (auto v = argValue(argc, argv, "--schedule"))    p.schedule      = scheduleOf(v);
    if (auto v = argValue(argc, argv, "--guidance"))    p.guidanceScale = floatOf("--guidance", v);
    if (auto v = argValue(argc, argv, "--cfg-rescale")) p.cfgRescale    = floatOf("--cfg-rescale", v);
    addLoras(argc, argv, record, folderOf(argc, argv, "--loras-dir", settings.config.loraBaseDir), p);

    if (auto v = argValue(argc, argv, "--strength")) request.strength   = floatOf("--strength", v);
    if (auto v = argValue(argc, argv, "--max-regions")) request.maxRegions = intOf("--max-regions", v);
    request.what.faces = !hasFlag(argc, argv, "--no-faces");
    request.what.hands = hasFlag(argc, argv, "--hands");
    if (!request.what.faces && !request.what.hands)
        throw std::invalid_argument("detail: --no-faces without --hands leaves nothing to redraw");
    if (auto v = argValue(argc, argv, "--boxes")) request.boxesPath = v;
    request.boxesOnly = hasFlag(argc, argv, "--boxes-only");
    if (request.boxesOnly && request.boxesPath.empty())
        throw std::invalid_argument("--boxes-only needs --boxes FILE");

    const std::string dir = folderOf(argc, argv, "--detectors-dir", settings.config.detectorDir).string();
    const char*       id  = argValue(argc, argv, "--detector", "");
    const detect::Catalog catalog = detect::scan(dir);
    for (const detect::Rejected& r : catalog.rejected)
        std::cerr << "detector not usable: " << r.reason << "\n";
    const detect::DetectorInfo* detector = detect::select(catalog.detectors, detect::Task::Pose, id);
    if (!detector) throw std::invalid_argument("no pose detector in " + dir);
    if (*id && detector->id != id) throw std::invalid_argument(std::string("no pose detector named ") + id);
    request.detector = *detector;

    Logger::info("=== detail ===");
    if (!notes.empty()) Logger::info(notesLine(notes));
    Logger::info(std::string("in=") + in + "  out=" + out + "  model=" + request.modelDir
                 + "  strength=" + std::to_string(request.strength)
                 + "  steps=" + std::to_string(p.numSteps) + "  seed=" + std::to_string(p.seed)
                 + (record ? "  (settings of the image)" : ""));

    sd::DetailOutcome outcome;
    try {
        outcome = sd::detailFile(request);
    } catch (const std::exception& e) {
        Logger::error(std::string("detail failed: ") + e.what());
        std::cerr << "detail failed: " << e.what() << "\n";
        return 1;
    }
    const std::string found = std::to_string(outcome.faces) + " face(s), " + std::to_string(outcome.hands)
                            + " hand(s) found";
    if (request.boxesOnly) {
        std::cout << "detail: boxes written to " << request.boxesPath << " (" << found << ")\n";
        return 0;
    }
    if (!outcome.written()) {
        std::cout << "detail: nothing redrawn, no file written (" << found << ")\n";
        return 2;
    }
    std::cout << "detail OK: " << out << "  (" << found << "; " << outcome.facesRedrawn
              << " face(s), " << outcome.handsRedrawn << " hand(s) redrawn)\n";
    return 0;
}

// One generation as the flags of generate describe it: the job
// jobbuilder::build() made of them, as it makes the window's.
struct GenerateRun {
    GenerationJob      job;
    std::optional<int> cancelAfter;   // --debug-cancel-after-steps
    std::string        fromImageNote; // what --from-image took, for the log
    std::vector<std::string> notes;   // what was taken from the settings, for the log
    std::vector<std::string> changed; // what build()'s rules changed of what was asked, said as warnings
};

// The flags of generate (also those of one line of a sequence file). Nothing is loaded or generated; a bad flag throws
// std::invalid_argument. `settings`: those of the run (of the sequence, for a
// line). `defaultOut`: the file written without --out; null when --out is required.
// The flags fill a jobbuilder::Request and build() applies the window's rules:
// what they change (an Edit has no hires pass and the size of its source, ...)
// is run as the window would run it and said as a warning, not refused.
GenerateRun parseGenerate(int argc, char** argv, const Settings& settings, const char* defaultOut) {
    // --from-image FILE: the settings of that image are the starting point of
    // the run, as Reuse does in the window; every flag below still applies and
    // wins. Without any other flag the run makes the same image again.
    std::optional<gallery::GenerationRecord> record;
    if (auto v = argValue(argc, argv, "--from-image")) record = readRecord(v);

    const std::optional<ModelChoice> modelArg = modelChoice(argc, argv);
    const char* promptArg = argValue(argc, argv, "--prompt");
    const char* negArg    = argValue(argc, argv, "--neg");
    // Another tool's text names its model as that tool calls it: which model
    // of the app it is, only the command says.
    if (record && record->otherTool.enabled && !modelArg)
        throw std::invalid_argument(std::string("--from-image: ") + argValue(argc, argv, "--from-image")
                                    + " was made by another tool, its model is a name only ("
                                    + (record->modelName.empty() ? std::string("none given") : record->modelName)
                                    + "): give --model or --model-dir");
    // The record's compiled strings are the ones the text encoders were given.
    const std::string model  = modelArg  ? modelArg->dir : record ? modelFolderOf(*record) : "models";
    const std::string modelId = modelArg ? modelArg->id : std::filesystem::path(model).filename().string();
    std::vector<std::string> notes;
    // The model's type and capabilities, which build()'s rules read; a broken
    // model.json stops the run here, before anything is loaded.
    const sd::ModelConfig modelConfig = sd::loadModelConfig(model);
    const char* out = outputArg(argc, argv, defaultOut);
    if (!out) throw std::invalid_argument("generate needs --out");

    // seed must be explicit for a golden run — the default -1 would be random.
    // With --from-image, "+N" counts from the image's seed.
    GenerationParams p;
    if (record) sd::applyRecord(*record, p);
    else        applyModelSettings(argc, argv, settings, modelId, p, notes);
    if (record && !record->otherTool.sampler.empty() && !hasFlag(argc, argv, "--sampler"))
        std::cerr << "from-image: the image's sampler " << record->otherTool.sampler << " is not in the app: "
                  << sd::samplerLabel(p.sampler, p.schedule) << " is used (--sampler and --schedule choose)\n";
    if (auto v = argValue(argc, argv, "--seed"))
        p.seed = resolveSeed(v, record ? std::optional<std::int64_t>(record->seed) : std::nullopt);
    if (auto v = argValue(argc, argv, "--steps"))       p.numSteps      = intOf("--steps", v, 1);
    if (auto v = argValue(argc, argv, "--sampler"))     p.sampler       = samplerOf(v);
    if (auto v = argValue(argc, argv, "--schedule"))    p.schedule      = scheduleOf(v);
    if (auto v = argValue(argc, argv, "--images"))      p.numImages     = intOf("--images", v, 1);
    // With --images above 1: the images also side by side in "<out>_sheet.png".
    if (hasFlag(argc, argv, "--contact-sheet"))         p.contactSheet  = true;
    if (auto v = argValue(argc, argv, "--guidance"))    p.guidanceScale = floatOf("--guidance", v);
    if (auto v = argValue(argc, argv, "--cfg-rescale")) p.cfgRescale    = floatOf("--cfg-rescale", v);
    // Debug: the latent the image is decoded from, as a NumPy file (SdPipeline.hpp).
    if (auto v = argValue(argc, argv, "--debug-save-latent")) sd::setDebugLatentPath(v);
    if (auto v = argValue(argc, argv, "--debug-save-cond"))   sd::setDebugCondPath(v);
    if (auto v = argValue(argc, argv, "--width"))       p.width         = intOf("--width", v, 1);
    if (auto v = argValue(argc, argv, "--height"))      p.height        = intOf("--height", v, 1);
    if (auto v = argValue(argc, argv, "--init"))        p.initImagePath = v;
    if (auto v = argValue(argc, argv, "--strength"))    p.strength      = floatOf("--strength", v);
    // Inpainting: a grey image, white = regenerate. Needs --init.
    if (auto v = argValue(argc, argv, "--mask"))        p.maskPath      = v;
    // What the painted area starts from: the source (default), the colours
    // around it, a plain colour or noise.
    if (auto v = argValue(argc, argv, "--mask-fill")) {
        const MaskFillChoice choice = maskFillOf(v);
        p.maskFill       = choice.fill;
        p.maskFillColour = choice.colour;
    }
    // The soft edge around the painted area, in pixels at the size of the run
    // (by the size without it: 8 px at 512, 16 px at 1024).
    if (auto v = argValue(argc, argv, "--mask-feather")) p.maskFeather = maskFeatherOf(v);
    // Outpainting: the source extended, the added band drawn by the run
    // ("left=256,right=128"). Needs --init.
    if (auto v = argValue(argc, argv, "--extend"))       p.extend      = extendOf(v);
    // A prompt per region: --region
    // "left,top,right,bottom:text", once per region; each is run with its text
    // followed by --prompt. --region-base W: the weight of --prompt alone over
    // the whole image.
    // With --from-image: the regions given take the place of all the image's.
    // A region's text is compiled as the window compiles the REGIONS card's.
    {
        std::vector<region::Region> given;
        for (const std::string& v : argValues(argc, argv, {"--region"})) {
            region::Region r = regionOf(v);
            r.text = PromptCompiler::compile(PromptParser::parse(r.text), modelConfig.type);
            given.push_back(std::move(r));
        }
        if (argCount(argc, argv, "--region") != static_cast<int>(given.size()))
            throw std::invalid_argument("--region: one region per flag (--region A --region B)");
        if (!given.empty()) p.regions = std::move(given);
    }
    if (auto v = argValue(argc, argv, "--region-base")) {
        if (p.regions.empty()) throw std::invalid_argument("--region-base: there is no --region");
        p.regionBase = regionBaseOf(v);
    }
    checkRegions(p.regions, p.regionBase);

    addLoras(argc, argv, record, folderOf(argc, argv, "--loras-dir", settings.config.loraBaseDir), p);

    // An image made from another one: that file is recorded by name only, and
    // the mask of an inpainting run not at all.
    if (record && record->img2img.enabled) {
        if (p.initImagePath.empty())
            throw std::invalid_argument("--from-image: the image was made from "
                                        + (record->img2img.source.empty() ? std::string("another image, not named")
                                                                          : record->img2img.source)
                                        + ": give it with --init");
        if (record->img2img.inpaint && p.maskPath.empty() && !record->img2img.extend.any())
            std::cerr << "from-image: the image was an inpainting run and its mask is not recorded: "
                         "without --mask the whole image is regenerated\n";
    }
    if (record && record->upscale.enabled)
        std::cerr << "from-image: the image is an upscale of " << record->upscale.source
                  << ": the run makes that source image again, not the upscale\n";
    // A mask and an extension belong to an Edit: build() would drop them.
    if (p.initImagePath.empty() && !p.maskPath.empty())
        throw std::invalid_argument("--mask needs --init: the image the mask is painted on");
    if (p.initImagePath.empty() && p.extend.any())
        throw std::invalid_argument("--extend needs --init: the image to extend");

    // Hires-fix flags (SD1.5 + dynamic-spatial SDXL; no-ops on non-hires-capable models).
    // ControlNet: one of the ControlNet folder by its name (--controlnet), or
    // an exported ControlNet folder (--controlnet-dir), and its control image (for
    // canny, the edges: white on black). --control-canny: the image is a
    // photo, its edges are detected first.
    if (hasFlag(argc, argv, "--control-canny") && !std::holds_alternative<controlnet::CannyEdges>(p.control.image))
        p.control.image = controlnet::CannyEdges{};
    // The thresholds mean something only when the edges are detected.
    if (auto* canny = std::get_if<controlnet::CannyEdges>(&p.control.image)) {
        if (auto v = argValue(argc, argv, "--canny-low"))  canny->low  = intOf("--canny-low", v);
        if (auto v = argValue(argc, argv, "--canny-high")) canny->high = intOf("--canny-high", v);
    }
    // --control-pose: the image is a photo of people, their pose is detected
    // and drawn first. --control-pose-hands: with the hands. --detector ID:
    // which pose detector (the first installed without it). --detectors-dir:
    // where the detectors are (the folder of the settings without it).
    if (hasFlag(argc, argv, "--control-pose") && !std::holds_alternative<controlnet::PoseOf>(p.control.image))
        p.control.image = controlnet::PoseOf{};
    if (auto* pose = std::get_if<controlnet::PoseOf>(&p.control.image)) {
        if (hasFlag(argc, argv, "--control-pose-hands")) pose->hands = true;
        if (auto v = argValue(argc, argv, "--detector")) pose->detector = v;
    }
    // --control-depth: the image is a photo, its depth is estimated first.
    // --detector ID and --detectors-dir as for a pose.
    if (hasFlag(argc, argv, "--control-depth") && !std::holds_alternative<controlnet::DepthOf>(p.control.image))
        p.control.image = controlnet::DepthOf{};
    if (auto* depth = std::get_if<controlnet::DepthOf>(&p.control.image)) {
        if (auto v = argValue(argc, argv, "--detector")) depth->detector = v;
    }
    p.control.detectorDir = folderOf(argc, argv, "--detectors-dir", settings.config.detectorDir).string();
    const std::filesystem::path controlnetsDir =
        folderOf(argc, argv, "--controlnets-dir", settings.config.controlnetDir);
    requireOneOf(argc, argv, "--controlnet", "--controlnet-dir");
    if (auto v = argValue(argc, argv, "--controlnet"))       p.control.modelDir  = controlnetNamed(controlnetsDir, v);
    if (auto v = argValue(argc, argv, "--controlnet-dir"))   p.control.modelDir  = v;
    if (auto v = argValue(argc, argv, "--control-image"))    p.control.imagePath = v;
    if (auto v = argValue(argc, argv, "--control-strength")) p.control.strength  = floatOf("--control-strength", v);
    // A control image given as it is to a depth ControlNet is cut to the run's
    // shape (no bars). Not for the ControlNet run of --from-image: that image
    // says how it was made, with bars before 2026-12-08.
    if (!(record && record->control.enabled) && !p.control.modelDir.empty())
        p.control.image = controlnet::givenFor(
            controlnet::readsFromName(std::filesystem::path(p.control.modelDir).filename().string()), p.control.image);
    // --from-image of an image made with a ControlNet: the ControlNet is looked
    // for by its id in the app's ControlNet folder; its image has to be given.
    if (record && record->control.enabled) {
        if (p.control.modelDir.empty()) {
            const auto dir = controlnetsDir / record->control.model;
            std::error_code ec;
            if (!std::filesystem::is_directory(dir, ec))
                throw std::invalid_argument("--from-image: ControlNet " + record->control.model
                                            + " not found in " + dir.parent_path().string()
                                            + ": give --controlnet-dir, or --controlnets-dir");
            p.control.modelDir = dir.string();
        }
        if (p.control.imagePath.empty())
            throw std::invalid_argument("--from-image: the image followed " + record->control.source
                                        + ": give it with --control-image");
    }
    if (hasFlag(argc, argv, "--hires"))                    p.hires.enabled  = true;
    if (hasFlag(argc, argv, "--no-hires"))                 p.hires.enabled  = false;
    if (auto v = argValue(argc, argv, "--hires-scale"))    p.hires.scale    = floatOf("--hires-scale", v);
    if (auto v = argValue(argc, argv, "--hires-strength")) p.hires.strength = floatOf("--hires-strength", v);
    if (auto v = argValue(argc, argv, "--hires-steps"))    p.hires.steps    = intOf("--hires-steps", v);
    if (auto v = argValue(argc, argv, "--hires-mode")) p.hires.mode = hiresModeOf(v);   // pixel without it
    // Upscaler mode: --hires-upscaler ID (default: the one chosen in the window),
    // --hires-upscaler-cpu to run it on the CPU.
    if (p.hires.mode == UpscaleMode::Upscaler) {
        // With --from-image: the upscaler of the image, unless another is given.
        const std::string recorded = record && record->hires.enabled ? record->hires.upscaler : std::string();
        const char* id = argValue(argc, argv, "--hires-upscaler", recorded.c_str());
        const auto list = upscale::scan(folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir));
        const upscale::UpscalerInfo* chosen = upscale::select(list, *id ? id : settings.config.upscalerId);
        if (!chosen || (*id && chosen->id != id))
            throw std::invalid_argument("--hires-mode upscaler: no such upscaler");
        p.hires.upscaler      = *chosen;
        p.hires.upscalerOnCpu = hasFlag(argc, argv, "--hires-upscaler-cpu");
    }

    // The job, built by jobbuilder::build() as the window's is.
    jobbuilder::Request request;
    // --prompt is what was typed: compiled with the model's quality boosters as
    // the window does. A prompt not given again is the image's own string, as
    // the text encoders were given it; the image's data then keeps the prompt
    // as typed when neither is given again.
    const std::vector<std::string> boosters = boostersOf(argc, argv, settings, modelId);
    const bool samePrompt = record && !promptArg && !negArg;
    const std::string recordedPositive = record ? record->compiledPrompt : std::string();
    const std::string recordedNegative = record ? record->compiledNegative : std::string();
    request.typedPrompt = samePrompt ? record->prompt
                                     : PromptParser::parse(promptArg ? promptArg : recordedPositive,
                                                           negArg ? negArg : recordedNegative);
    if (promptArg) {
        request.boosters = boosters;
        noteBoosters(boostersToAdd(PromptParser::parse(promptArg), boosters), notes);
    } else {
        request.givenPrompt = recordedPositive;
    }
    if (!negArg) request.givenNegative = recordedNegative;
    request.outputPath   = out;
    request.modelDir     = model;
    // With --model, the model's id and name; else the model's folder name
    // stands in for both.
    request.modelId      = modelId;
    request.modelName    = modelArg ? modelArg->name : std::filesystem::path(model).filename().string();
    request.modelType    = modelConfig.type;
    request.capabilities = {modelConfig.vaeEncoderAvailable, modelConfig.loraCompatible,
                            modelConfig.hiresCapable, modelConfig.pixelHiresCapable};
    // A LoRA is applied as given, whatever the model's capability says (addLoras).
    request.loras            = std::move(p.loras);
    request.lorasAsGiven     = true;
    request.control          = p.control;
    request.detectorDir      = p.control.detectorDir;
    request.givenRegions     = std::move(p.regions);
    request.givenRegionBase  = p.regionBase;
    request.maskPath         = p.maskPath;
    // The seed resolved above (of the image, --seed); without one a seed is
    // drawn, and said.
    request.seedLocked = p.seed >= 0;
    request.seedText   = std::to_string(p.seed);
    request.freshSeed  = sd::randomSeed();
    if (p.hires.mode == UpscaleMode::Upscaler) {
        request.hiresUpscaler = &p.hires.upscaler;
        request.upscalerOnCpu = p.hires.upscalerOnCpu;
    }
    // The PNG carries its generation data, as an image made in the app does
    // (gallery/ImageMetadata.hpp). --no-generation-data leaves it out: the
    // golden harness passes it, its files are compared byte for byte with
    // goldens that have none.
    request.generationData = !hasFlag(argc, argv, "--no-generation-data");
    request.panel = p;
    jobbuilder::Built built = jobbuilder::build(request);
    if (built.seed.drawn) notes.push_back("seed " + std::to_string(built.seed.value) + " drawn");

    // Cancel-restore harness hook: cancel after N cumulative denoise steps.
    std::optional<int> cancelAfter;
    if (auto v = argValue(argc, argv, "--debug-cancel-after-steps")) cancelAfter = intOf("--debug-cancel-after-steps", v);

    GenerateRun run{std::move(built.job), cancelAfter, {}, std::move(notes), std::move(built.changed)};
    if (record)
        run.fromImageNote = std::string("from-image: settings of ") + argValue(argc, argv, "--from-image")
                          + " (seed " + std::to_string(record->seed) + ")";
    return run;
}

// The log lines of a run, written just before it.
void logGenerate(const GenerateRun& run) {
    const GenerationParams& p = run.job.params;
    const std::optional<int>& cancelAfter = run.cancelAfter;
    Logger::info("=== generate ===");
    // A photo given to a pose or depth ControlNet without the flag that reads
    // it gave an image that follows nothing, without a word (QA passes 15, 16).
    if (!p.control.modelDir.empty() && !p.control.imagePath.empty()) {
        const std::string note = controlnet::asGivenWarning(
            controlnet::readsFromName(std::filesystem::path(p.control.modelDir).filename().string()),
            p.control.image);
        if (!note.empty()) {
            Logger::warn(note);
            std::cerr << "warning: " << note << "\n";
        }
    }
    if (!run.fromImageNote.empty()) Logger::info(run.fromImageNote);
    if (!run.notes.empty()) Logger::info(notesLine(run.notes));
    // What the window's rules changed of what was asked (jobbuilder::build).
    for (const std::string& c : run.changed) {
        Logger::warn(c);
        std::cerr << "warning: " << c << "\n";
    }
    Logger::info(std::string("model=") + run.job.modelDir + "  out=" + run.job.outputPath
                 + "  seed=" + std::to_string(p.seed)
                 + "  steps=" + std::to_string(p.numSteps)
                 + "  images=" + std::to_string(p.numImages)
                 + "  guidance=" + std::to_string(p.guidanceScale)
                 + (p.hires.enabled
                        ? ("  hires=on scale=" + std::to_string(p.hires.scale)
                           + " strength=" + std::to_string(p.hires.strength))
                        : std::string())
                 + (p.loras.empty()
                        ? std::string()
                        : ("  lora=" + p.loras.front().path
                           + " scale=" + std::to_string(p.loras.front().scale)))
                 + (cancelAfter ? ("  cancel-after-steps=" + std::to_string(*cancelAfter)) : std::string())
                 + (p.initImagePath.empty()
                        ? std::string()
                        : ("  init=" + p.initImagePath + "  strength=" + std::to_string(p.strength))));
}

// What one run of a sequence measured. A pass's time per step is taken between
// its first and its last step (the setup before the first step is left out:
// the decode and encode of a Pixel hires pass, the upscaler of an Upscaler one).
struct RunTiming {
    bool   ok = false;
    double totalS = 0, loadS = 0, textS = 0, decodeS = 0;
    int    baseSteps = 0, hiresSteps = 0;
    double baseSecPerStep = 0, hiresSecPerStep = 0;   // 0: fewer than two steps
    long long gpuBeforeMb = -1, gpuPeakMb = -1, gpuAfterMb = -1;   // -1: not read
};

// One run of a sequence, on a thread of its own as a run from the window is
// (ONNX Runtime keeps some GPU state per thread), timed from its stage and
// step counter. The card is read before, every 100 ms during, and after.
RunTiming runTimed(const GenerateRun& run) {
    using Clock = std::chrono::steady_clock;
    const auto seconds = [](Clock::duration d) { return std::chrono::duration<double>(d).count(); };
    const auto usedMb = [] {
        const gpu::GpuMemory m = gpu::readGpuMemory();
        return m.detected ? static_cast<long long>(m.usedMb) : -1LL;
    };

    RunTiming t;
    t.gpuBeforeMb = t.gpuPeakMb = usedMb();
    std::atomic<int>             step{0};
    std::atomic<GenerationStage> stage{GenerationStage::Idle};
    std::atomic<bool>            done{false};
    bool                         ok = false;

    const Clock::time_point start = Clock::now();
    std::jthread worker([&] {
        ok = runOne(run.job.prompt, run.job.negativePrompt, run.job.outputPath, run.job.params, run.job.modelDir,
                    std::nullopt, &step, &stage);
        done.store(true);
    });

    // The steps of each pass: when its first and its last were seen.
    struct Pass { int steps = 0; Clock::time_point first, last; };
    Pass base, hires;
    Pass* denoising = nullptr;                       // the last denoising pass seen
    GenerationStage   seenStage = GenerationStage::Idle;
    Clock::time_point stageSince = start, lastGpuRead = start;
    int               seenStep  = 0;
    const auto closeStage = [&](Clock::time_point now) {
        const double s = seconds(now - stageSince);
        if (seenStage == GenerationStage::LoadingModel)       t.loadS   += s;
        else if (seenStage == GenerationStage::EncodingText)  t.textS   += s;
        else if (seenStage == GenerationStage::DecodingImage) t.decodeS += s;
        stageSince = now;
    };
    while (true) {
        const bool finished = done.load();
        const Clock::time_point now = Clock::now();
        // The steps first, and given to the pass seen at the last look: the
        // last step of the base pass and the switch to the hires stage can
        // come within the same millisecond, the first hires step cannot.
        const int s = step.load();
        // The counter starts again at 0 for each image of a batch.
        const int added = s >= seenStep ? s - seenStep : s;
        if (added > 0 && denoising) {
            if (denoising->steps == 0) denoising->first = now;
            denoising->steps += added;
            denoising->last   = now;
        }
        seenStep = s;
        const GenerationStage st = stage.load();
        if (st != seenStage) {
            closeStage(now);
            seenStage = st;
            if (st == GenerationStage::Denoising)      denoising = &base;
            if (st == GenerationStage::HiresDenoising) denoising = &hires;
        }
        if (now - lastGpuRead >= std::chrono::milliseconds(100)) {
            t.gpuPeakMb = std::max(t.gpuPeakMb, usedMb());
            lastGpuRead = now;
        }
        if (finished) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    worker.join();
    const Clock::time_point end = Clock::now();
    closeStage(end);

    const auto perStep = [&](const Pass& pass) {
        return pass.steps >= 2 ? seconds(pass.last - pass.first) / (pass.steps - 1) : 0.0;
    };
    t.ok              = ok;
    t.totalS          = seconds(end - start);
    t.baseSteps       = base.steps;
    t.hiresSteps      = hires.steps;
    t.baseSecPerStep  = perStep(base);
    t.hiresSecPerStep = perStep(hires);
    t.gpuAfterMb      = usedMb();
    t.gpuPeakMb       = std::max(t.gpuPeakMb, t.gpuAfterMb);
    return t;
}

// sequence FILE [--repeat N] [--out-dir DIR] [--config FILE | --no-config]: the runs of FILE one
// after the other in this one process, the model cache shared, as runs made
// one after the other in the window (docs/golden_harness.md, "Several
// runs in one process"). One run per line, written with the flags of
// generate (quoted as in a shell; a line starting with '#' is a
// comment). --repeat N: the whole file N times. Without --out on a line its
// image goes to DIR/r<repeat>_l<line>.png (DIR: assets/generated/sequence).
// Every line is read before the first run, so a bad one stops nothing midway.
// For each run one line "SEQ key=value ..." on the standard output.
// Exit code 1 when a run failed; the runs after it are still made.
int runSequence(int argc, char** argv) {
    const char* file = operandOf(argc, argv);
    const Settings settings = readSettings(argc, argv);   // of every line
    int repeat = 1;
    if (auto v = argValue(argc, argv, "--repeat")) repeat = intOf("--repeat", v);
    if (repeat < 1) throw std::invalid_argument("--repeat: 1 or more");
    const std::filesystem::path outDir = argValue(argc, argv, "--out-dir", "assets/generated/sequence");

    std::ifstream in(file);
    if (!in) throw std::invalid_argument(std::string("sequence: could not read ") + file);

    struct Line { int number; bool outGiven; GenerateRun run; };
    std::vector<Line> lines;
    std::string text;
    for (int number = 1; std::getline(in, text); ++number) {
        std::vector<std::string> words;
        try {
            words = splitLine(text);
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("line " + std::to_string(number) + ": " + e.what());
        }
        if (words.empty()) continue;
        words.insert(words.begin(), "image_generator");
        std::vector<char*> args;
        args.reserve(words.size());
        for (std::string& w : words) args.push_back(w.data());
        const int n = static_cast<int>(args.size());
        try {
            requireKnownFlags(kSequenceLine, n, args.data());
            // A path of a line is counted as one of the command line is.
            words = withAbsolutePaths(kSequenceLine, n, args.data(), g_launchDir);
            for (std::size_t k = 0; k < words.size(); ++k) args[k] = words[k].data();
            const bool outGiven = outputArg(n, args.data()) != nullptr;
            GenerateRun run = parseGenerate(n, args.data(), settings, "");
            lines.push_back({number, outGiven, std::move(run)});
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument("line " + std::to_string(number) + ": " + e.what());
        }
    }
    if (lines.empty()) throw std::invalid_argument(std::string("sequence: no run in ") + file);

    std::error_code ec;
    std::filesystem::create_directories(outDir, ec);
    const int total = repeat * static_cast<int>(lines.size());
    Logger::info(settingsLine(settings));
    Logger::info("=== sequence === " + std::string(file) + ": " + std::to_string(lines.size())
                 + " run(s) x " + std::to_string(repeat));
    std::cout << "sequence: " << file << ", " << lines.size() << " run(s) x " << repeat << "\n";

    bool allOk = true;
    int  index = 0;
    for (int r = 1; r <= repeat && !g_stop.stop_requested(); ++r) {
        for (Line& line : lines) {
            if (g_stop.stop_requested()) break;
            ++index;
            GenerateRun run = line.run;
            if (!line.outGiven)
                run.job.outputPath =
                    (outDir / ("r" + std::to_string(r) + "_l" + std::to_string(line.number) + ".png")).string();
            Logger::info("--- sequence run " + std::to_string(index) + "/" + std::to_string(total)
                         + " (repeat " + std::to_string(r) + ", line " + std::to_string(line.number) + ")");
            logGenerate(run);
            const RunTiming t = runTimed(run);
            allOk = allOk && t.ok;

            char row[512];
            std::snprintf(row, sizeof row,
                          "SEQ run=%d repeat=%d line=%d ok=%d total_s=%.2f load_s=%.2f text_s=%.2f "
                          "base_steps=%d base_s_per_step=%.3f hires_steps=%d hires_s_per_step=%.3f "
                          "decode_s=%.2f gpu_before_mb=%lld gpu_peak_mb=%lld gpu_after_mb=%lld",
                          index, r, line.number, t.ok ? 1 : 0, t.totalS, t.loadS, t.textS,
                          t.baseSteps, t.baseSecPerStep, t.hiresSteps, t.hiresSecPerStep,
                          t.decodeS, t.gpuBeforeMb, t.gpuPeakMb, t.gpuAfterMb);
            Logger::info(row);
            std::cout << row << '\n' << std::flush;   // seen as soon as the run ends
        }
    }
    if (g_stop.stop_requested()) return kStoppedExitCode;
    std::cout << "sequence " << (allOk ? "OK" : "FAILED (a run failed: see the log)") << "\n";
    return allOk ? 0 : 1;
}

// gpu-info: what the app detects of the graphics card's memory.
int runGpuInfo(int, char**) {
    const gpu::GpuMemory m = gpu::readGpuMemory();
    std::cout << "GPU memory: " << gpu::describe(m) << "\n";
    if (m.detected)
        std::cout << "total=" << m.totalMb << " MiB  used=" << m.usedMb << " MiB  free="
                  << m.freeMb() << " MiB  meter=\"" << gpu::meterText(m) << "\"\n";
    return m.detected ? 0 : 1;
}

int runGenerate(int argc, char** argv) {
    const Settings settings = readSettings(argc, argv);
    const GenerateRun run = parseGenerate(argc, argv, settings, nullptr);
    Logger::info(settingsLine(settings));
    logGenerate(run);
    const std::string&        prompt      = run.job.prompt;
    const std::string&        neg         = run.job.negativePrompt;
    const std::string&        model       = run.job.modelDir;
    const std::string&        out         = run.job.outputPath;
    const GenerationParams&   p           = run.job.params;
    const std::optional<int>& cancelAfter = run.cancelAfter;

    // Cancel-restore mode: run a first generation that self-cancels mid-pass
    // (pick N inside the hires pass), then — in the SAME process, sharing the
    // static ModelManager cache — a clean native generation to --out. If
    // ScopedLatentResolution failed to restore ctx dims on the cancel path, the
    // second (native) output would be wrong; comparing it to an existing native
    // golden proves the restore.
    if (cancelAfter) {
        const std::string cancelledOut = std::string(out) + ".cancelled.png";
        Logger::info("cancel-restore: pass 1 self-cancels after "
                     + std::to_string(*cancelAfter) + " steps → " + cancelledOut);
        runOne(prompt, neg, cancelledOut, p, model, cancelAfter);   // may abort mid-hires
        if (g_stop.stop_requested()) return kStoppedExitCode;

        GenerationParams nativeParams = p;
        nativeParams.hires.enabled = false;   // pass 2: native, no hires
        Logger::info("cancel-restore: pass 2 native generation → " + std::string(out));
        if (!runOne(prompt, neg, out, nativeParams, model, std::nullopt))
            return 1;
        if (g_stop.stop_requested()) return kStoppedExitCode;
        std::cout << "generate OK (cancel-restore): " << out << "\n";
        return 0;
    }

    if (!runOne(prompt, neg, out, p, model, std::nullopt))
        return 1;
    // A run that Ctrl+C stopped wrote no image: it is no "OK".
    if (g_stop.stop_requested()) return kStoppedExitCode;
    std::cout << "generate OK: " << out << "  (seed " << p.seed << ")\n";

    // --then-upscale ID: upscale the image just made, in the same process, so
    // with the SD model still loaded, as the Upscale button does in the window.
    // Written next to --out as "<out>.upscaled.png".
    if (auto id = argValue(argc, argv, "--then-upscale")) {
        const auto list = upscale::scan(folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir));
        const upscale::UpscalerInfo* chosen = upscale::select(list, id);
        if (!chosen || chosen->id != id)
            throw std::invalid_argument(std::string("no upscaler with id ") + id);
        const std::string upOut = std::string(out) + ".upscaled.png";
        try {
            if (!sd::upscaleFile(out, upOut, *chosen, chosen->scale, {}, g_stop.get_token())) return kStoppedExitCode;
        } catch (const std::exception& e) {
            Logger::error(std::string("then-upscale failed: ") + e.what());
            std::cerr << "then-upscale failed: " << e.what() << "\n";
            return 1;
        }
        std::cout << "then-upscale OK: " << upOut << "\n";
    }
    return 0;
}

// What runs each command of kCommands.
struct Runner {
    std::string_view name;
    int (*run)(int, char**);
};
constexpr Runner kRunners[] = {
    {"generate", runGenerate},     {"upscale", runUpscale},       {"detail", runDetail},
    {"recolour", runRecolour},     {"sheet", runSheet},           {"info", runInfo},
    {"detect", runDetect},         {"canny", runCanny},           {"gpu-info", runGpuInfo},
    {"python-env", runPythonEnv},  {"train start", runTrainStart}, {"train list", runTrainList},
    {"train delete", runTrainDelete}, {"sequence", runSequence},
};

// The commands that stop when asked (g_stop); the others are ended at once.
bool canStop(std::string_view command) {
    return command == "generate" || command == "sequence" || command == "upscale" || command == "train start";
}

} // namespace

bool stopAsked() { return g_stop.stop_requested(); }

std::optional<int> maybeRunHeadless(int argc, char** argv, const std::filesystem::path& launchDir) {
    if (argc < 2) return std::nullopt;
    g_launchDir = launchDir;
    const Command* command = nullptr;
    try {
        if (std::string_view(argv[1]) == "--version") {
            std::cout << versionText();
            return 0;
        }
        if (const auto help = helpAsked(argc, argv)) {
            std::cout << *help;
            return 0;
        }
        const Asked asked = findCommand(argc, argv);
        command = asked.command;
        // The command's own arguments: the program, then what follows the command.
        std::vector<char*> args{argv[0]};
        args.insert(args.end(), argv + asked.first, argv + argc);
        const int n = static_cast<int>(args.size());
        // A flag the command does not have stops the run here, before anything is loaded.
        requireKnownFlags(*command, n, args.data());
        // Its paths, counted from the folder the command was typed in.
        std::vector<std::string> own = withAbsolutePaths(*command, n, args.data(), launchDir);
        for (std::size_t k = 0; k < own.size(); ++k) args[k] = own[k].data();
        const auto runner = std::find_if(std::begin(kRunners), std::end(kRunners),
                                         [&](const Runner& r) { return r.name == command->name; });
        if (runner == std::end(kRunners))
            throw std::logic_error("no runner for the command " + std::string(command->name));

        std::signal(SIGINT, onInterrupt);
        std::signal(SIGTERM, onInterrupt);
#if defined(SIGBREAK)
        std::signal(SIGBREAK, onInterrupt);   // Windows: Ctrl+Break, the console closed
#endif
        const InterruptWatch watch(std::string(command->name), canStop(command->name));
        const int code = runner->run(n, args.data());
        if (!stopAsked()) return code;
        Logger::info(std::string(command->name) + ": stopped");
        std::cout << command->name << ": stopped\n";
        return kStoppedExitCode;
    } catch (const std::invalid_argument& e) {
        // A bad command line (see argValue): nothing was loaded or generated.
        const std::string hint = command ? "image_generator help " + std::string(command->name)
                                         : std::string("image_generator help");
        // Said once, to the terminal, and not through the logger, which would
        // print it a second time with its prefix: a refusal is not a run.
        std::cerr << "bad command line: " << e.what() << "\n(" << hint << ")\n";
        return 1;
    }
}

} // namespace headless
