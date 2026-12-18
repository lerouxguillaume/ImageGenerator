#include "CommandLineMain.hpp"

#include "BadCommandLine.hpp"
#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "HeadlessArgs.hpp"
#include "HeadlessDelete.hpp"
#include "HeadlessDetail.hpp"
#include "HeadlessSharpen.hpp"
#include "HeadlessDetect.hpp"
#include "HeadlessEnhance.hpp"
#include "HeadlessGenerate.hpp"
#include "HeadlessImageTools.hpp"
#include "HeadlessImport.hpp"
#include "HeadlessList.hpp"
#include "HeadlessSystem.hpp"
#include "HeadlessTrain.hpp"
#include "Interrupt.hpp"
#include "../import/ModelStore.hpp"
#include "../managers/Logger.hpp"
#include "BuildInfo.hpp"   // generated: cmake/BuildInfo.cmake

#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <onnxruntime_cxx_api.h>   // the runtime's version, for --version

namespace headless {
namespace {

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

// The command's name on the log lines of the thread that makes one (logTagOf).
class CommandTag {
public:
    explicit CommandTag(std::string_view command) {
        if (const std::string_view tag = logTagOf(command); !tag.empty()) tag_.emplace(std::string(tag));
    }

private:
    std::optional<Logger::ThreadTag> tag_;
};

class InterruptWatch {
public:
    InterruptWatch(std::string command, bool canStop)
        : thread_([command = std::move(command), canStop](const std::stop_token& done) {
              using Clock = std::chrono::steady_clock;
              const CommandTag  tag(command);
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

// What runs each command of kCommands.
struct Runner {
    std::string_view name;
    int (*run)(int, char**);
    // Reads the model list (--model, an image's model): what earlier imports
    // left is put right first, and a lost list rebuilt, as at a window start.
    bool readsModels = false;
    // In place of `run`, for a command that works on the process's pipeline
    // (a generation, or a model's files replaced under it).
    int (*runOnPipeline)(int, char**, sd::Pipeline&) = nullptr;
};
// sequence is the one command that is also given the folder it was typed in
// (the paths of its file's lines are counted from it), so it is not in the table.
constexpr std::string_view kSequence = "sequence";
constexpr Runner kRunners[] = {
    {"generate", nullptr, true, runGenerate}, {"upscale", nullptr, false, runUpscale}, {"detail", nullptr, true, runDetail},
    {"sharpen", nullptr, true, runSharpen},
    {"recolour", runRecolour},     {"sheet", runSheet},           {"info", runInfo},
    {"detect", runDetect},         {"canny", runCanny},           {"gpu-info", runGpuInfo},
    {"python-env", runPythonEnv},  {"import", nullptr, true, runImport}, {"train start", runTrainStart, true},
    {"train list", runTrainList},  {"list", runList},
    {"delete", runDelete},
    {"enhance", runEnhance, true},
    {"train delete", runTrainDelete},
};

// The commands that stop when asked (g_stop); the others are ended at once.
bool canStop(std::string_view command) {
    return command == "generate" || command == "sequence" || command == "upscale" || command == "sharpen" || command == "train start"
        || command == "import" || command == "enhance";
}

} // namespace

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

bool stopAsked() { return g_stop.stop_requested(); }
std::stop_token stopToken() { return g_stop.get_token(); }

std::optional<int> maybeRunHeadless(int argc, char** argv, const std::filesystem::path& launchDir,
                                    sd::Pipeline& pipeline, WindowRun& window) {
    if (argc < 2) return std::nullopt;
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
        // The run's log is named by its command (it opens at the first line).
        Logger::nameRun(command->name);
        // The command's own arguments: the program, then what follows the command.
        std::vector<char*> args{argv[0]};
        args.insert(args.end(), argv + asked.first, argv + argc);
        const int n = static_cast<int>(args.size());
        if (command->name == "python-env" && n > 1) refusePythonEnvState(args[1]);
        // A flag the command does not have stops the run here, before anything is loaded.
        requireKnownFlags(*command, n, args.data());
        // Its paths, counted from the folder the command was typed in.
        std::vector<std::string> own = withAbsolutePaths(*command, n, args.data(), launchDir);
        for (std::size_t k = 0; k < own.size(); ++k) args[k] = own[k].data();
        if (command->name == kWindowCommand) {
            if (const char* shot = argValue(n, args.data(), "--debug-shot")) window.shot = shot;
            if (const char* ms = argValue(n, args.data(), "--debug-exit-after"))
                window.exitAfterMs = intOf("--debug-exit-after", ms, 1);
            if (const char* seed = argValue(n, args.data(), "--debug-seed")) {
                // A seed the window can lock: not negative (that asks for a random one).
                const std::int64_t value = resolveSeed(seed, std::nullopt);
                if (value < 0) throw BadCommandLine("--debug-seed: a seed from 0, not " + std::string(seed));
                window.seed = value;
            }
            if (const char* press = argValue(n, args.data(), "--debug-press")) {
                const std::string_view given = press;
                const std::size_t at = given.rfind('@');
                if (at == std::string_view::npos || at == 0)
                    throw BadCommandLine("--debug-press: a control and a time, as create.generate@3000, not "
                                         + std::string(given));
                window.pressControl = std::string(given.substr(0, at));
                window.pressAfterMs = intOf("--debug-press", given.substr(at + 1), 0);
            }
            if (const char* dropped = argValue(n, args.data(), "--debug-drop")) window.dropped = dropped;
            window.components = hasFlag(n, args.data(), "--debug-components");
            window.busyCard = hasFlag(n, args.data(), "--debug-busy-card");
            if (const char* ms = argValue(n, args.data(), "--debug-crash-after"))
                window.crashAfterMs = intOf("--debug-crash-after", ms, 1);
            // Given once per field: every one is read.
            for (int i = 1; i + 1 < n; ++i) {
                if (std::string_view(args[static_cast<std::size_t>(i)]) != "--debug-type") continue;
                const std::string_view given = args[static_cast<std::size_t>(i) + 1];
                const std::size_t equals = given.find('=');
                const std::size_t at     = given.rfind('@');
                if (equals == std::string_view::npos || equals == 0 || at == std::string_view::npos || at < equals)
                    throw BadCommandLine("--debug-type: a field, a text and a time, as create.prompt=a cat@1000, not "
                                         + std::string(given));
                window.typed.push_back({std::string(given.substr(0, equals)),
                                        std::string(given.substr(equals + 1, at - equals - 1)),
                                        intOf("--debug-type", given.substr(at + 1), 0)});
            }
            return std::nullopt;
        }
        const auto runner = std::find_if(std::begin(kRunners), std::end(kRunners),
                                         [&](const Runner& r) { return r.name == command->name; });
        const bool sequence = command->name == kSequence;
        if (runner == std::end(kRunners) && !sequence)
            throw std::logic_error("no runner for the command " + std::string(command->name));

        std::signal(SIGINT, onInterrupt);
        std::signal(SIGTERM, onInterrupt);
#if defined(SIGBREAK)
        std::signal(SIGBREAK, onInterrupt);   // Windows: Ctrl+Break, the console closed
#endif
        const InterruptWatch watch(std::string(command->name), canStop(command->name));
        const CommandTag     tag(command->name);
        if (sequence || runner->readsModels)
            model_store::repairAtStart(
                model_store::modelsDir(), folderOf(n, args.data(), "--controlnets-dir", readSettings(n, args.data()).config.controlnetDir));
        const int code = sequence                ? runSequence(n, args.data(), launchDir, pipeline)
                       : runner->runOnPipeline ? runner->runOnPipeline(n, args.data(), pipeline)
                                               : runner->run(n, args.data());
        if (!stopAsked()) return code;
        Logger::info(std::string(command->name) + ": stopped");
        std::cout << command->name << ": stopped\n";
        return kStoppedExitCode;
    } catch (const BadCommandLine& e) {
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
