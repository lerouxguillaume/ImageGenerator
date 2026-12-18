#include "engine/EngineJob.hpp"
#include "headless/CommandLineMain.hpp"
#include "import/PythonEnvManager.hpp"
#include "llm/OrtLlmEnhancer.hpp"
#include "managers/Logger.hpp"
#include "platform/CrashTrace.hpp"
#include "platform/ExclusiveLock.hpp"
#include "platform/ExecutablePath.hpp"
#include "sd/ort/SdLoader.hpp"
#include "sd/ort/SdPipeline.hpp"
#include "window/WindowMain.hpp"

#include <csignal>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <string>

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#include <limits.h>
#else
#include <unistd.h>
#endif

namespace {

const char* getSignalName(int sig) {
    if (sig == SIGSEGV) return "SIGSEGV";
    if (sig == SIGABRT) return "SIGABRT";
    if (sig == SIGFPE)  return "SIGFPE";
    return "unknown signal";
}

// The crash can come from a thread that holds the logger's mutex (or from
// inside the allocator): no Logger::error here, only plain writes.
void onSignal(int sig) {
    Logger::crashLine(getSignalName(sig));
    std::_Exit(1);
}

void onTerminate() {
    try {
        std::rethrow_exception(std::current_exception());
    } catch (const std::exception& e) {
        Logger::error("Unhandled exception: " + std::string(e.what()));
    } catch (...) {
        Logger::error("Unhandled unknown exception");
    }
    std::_Exit(1);
}

// A command's last console line: where its log is, after the release's own
// line; a command that wrote none (help, --version, a command line refused)
// says nothing.
void sayLogPath() {
    // Flushed: the path after a GPU error ends the process at once, which flushes nothing.
    if (const std::string log = Logger::currentPath(); !log.empty()) std::cout << "Log: " << log << '\n' << std::flush;
}

// The model the pipeline keeps loaded is freed here, while the CUDA runtime is
// alive: freed after its shutdown (when the cache was a static, at static
// destruction), its sessions throw ("driver shutting down") and turn a
// successful run into exit code 1. The pipeline is main()'s own for the same
// reason: what is left of it goes when main() returns, before any static.
//
// After a failed inference call (out of GPU memory) the release itself can throw
// from inside ONNX Runtime's own destructors ("CUDA failure 2 ... cudaFreeHost"),
// which no catch here can stop: the process ended on "Unhandled exception". In
// that case nothing is released and the process leaves at once; the system frees
// the memory, and the pipeline is not destroyed either. The LLM library is not
// shut down on that path either: its shutdown frees card memory the same way.
// On Windows the process is ended by TerminateProcess, not std::_Exit: _Exit
// goes through ExitProcess, which still runs each DLL's own shutdown (ONNX
// Runtime's, whose CUDA frees throw there, and the LLM library's, whose
// shutdown not called was the crash on close of QA pass 35b). TerminateProcess
// runs none. On Linux std::_Exit already runs no library's shutdown.
void releaseModelBeforeExit(sd::Pipeline& pipeline, int exitCode, bool isCommand) {
    if (pipeline.inferenceFailureSeen()) {
        Logger::info("Exit after a GPU error: nothing more is released, the process ends now.");
        if (isCommand) sayLogPath();
        std::cerr << std::flush;
#if defined(_WIN32)
        TerminateProcess(GetCurrentProcess(), static_cast<UINT>(exitCode));
#endif
        std::_Exit(exitCode);
    }
    // The LLM library first: every LLM object is gone here (a command's with
    // the command), and the library gives back
    // its hold on ONNX Runtime before the app gives back its own.
    OrtLlmEnhancer::shutdownLibrary();
    try {
        pipeline.releaseModels();
    } catch (const std::exception& e) {
        Logger::error("Releasing the model at exit failed: " + std::string(e.what()));
    }
    if (isCommand) sayLogPath();
}

#if defined(_WIN32)
// The log lines are UTF-8, but a console decodes what it is sent with its own
// output code page (850, 437, ...): started from PowerShell, "σ" and "→" came
// out as "¤â" and "Ô Ç…". The console is set to UTF-8 while the app runs and
// given its code page back at exit, because the setting belongs to the console
// and would otherwise stay changed in the user's shell. Without a console
// (output redirected, or none) both calls fail and nothing changes.
struct ConsoleUtf8 {
    UINT previous = GetConsoleOutputCP();
    ConsoleUtf8()  { if (previous != 0 && previous != CP_UTF8) SetConsoleOutputCP(CP_UTF8); }
    ~ConsoleUtf8() { if (previous != 0 && previous != CP_UTF8) SetConsoleOutputCP(previous); }
};
#endif

// ONNX Runtime's official builds send usage data to Microsoft by default since
// 1.31 (its Privacy.md). This variable, set before the runtime is first used,
// keeps the uploader, the events and the device identifier from being created
// for the whole process. The app is local: it is always set, and a value the
// user had is replaced. On Windows both the process's variables and the C
// runtime's copy are written, since the runtime DLL may read either.
void disableOrtTelemetry() {
#if defined(_WIN32)
    SetEnvironmentVariableA("ORT_DISABLE_TELEMETRY", "1");
    _putenv_s("ORT_DISABLE_TELEMETRY", "1");
#else
    setenv("ORT_DISABLE_TELEMETRY", "1", 1);
#endif
}

}  // namespace

int main(int argc, char** argv) {
    disableOrtTelemetry();
#if defined(_WIN32)
    const ConsoleUtf8 consoleUtf8;
#endif
    // Where the command was typed: its paths are counted from there, while the
    // app itself works from its own folder.
    std::error_code launchError;
    std::filesystem::path launchDir = std::filesystem::current_path(launchError);
    if (launchError) launchDir = platform::executableDir();
    std::filesystem::current_path(platform::executableDir());
    // The instance claim, first and for the whole process: whether another
    // Image Generator of this folder runs (a window, a command) is known before
    // the log opens and before any command, which reads it for the busy card.
    // One that cannot be tried counts as the first.
    const platform::ExclusiveLock instance =
        platform::ExclusiveLock::tryTake(platform::executableDir() / ".instance.lock");
    Logger::setPrimaryInstance(instance.state() != platform::ExclusiveLock::State::Held);
    // One log file per run (Logger::Run). The window opens it at once; a
    // command at its first log line, so that help, --version or a command line
    // that is refused before anything is done make no file.
    // Under its header the log says which build writes it, as --version does.
    {
        std::string build = headless::versionText();
        while (!build.empty() && build.back() == '\n') build.pop_back();
        Logger::setBuildLine(build);
    }
    {
        Logger::Run run;
        run.dir         = (platform::executableDir() / "logs").string();
        run.oldNamesDir = platform::executableDir().string();
        if (argc < 2) {
            run.kind = "window";
            Logger::open(run);
        } else {
            Logger::openAtFirstLine(std::move(run));   // named by the command (nameRun)
        }
    }

    std::set_terminate(onTerminate);
    // abort() goes through the signal alone, on every system.
    std::signal(SIGABRT, onSignal);
#if !defined(_WIN32)
    std::signal(SIGSEGV, onSignal);
    std::signal(SIGFPE,  onSignal);
#endif
    // Windows: our own filter in place of MinGW's: the [CRASH] line with its
    // module, and a minidump beside the run's log. SIGSEGV and SIGFPE are left
    // to the system there: the exe and Qt's DLLs share msvcrt's table of
    // signals, and a MinGW or msvcrt handler met before the filter called a
    // handler set in it, which ended the process with "[CRASH] SIGSEGV", exit
    // code 1 and no dump (QA pass 40). Left at their default, those handlers
    // pass the exception on to the filter. Nothing elsewhere.
    crashtrace::install();

    // With a command: it runs without the window, and nothing of Qt is made
    // (headless/CommandLine.hpp). Without any, or with the command `window`:
    // nothing is returned and the window opens.
    // The one pipeline of the process, and the one image model it keeps
    // loaded: the command's, or the window's.
    sd::Pipeline pipeline;
    // Its engine, for the models of this version's import: started by the
    // first run that needs it, with the Python of the app's environment.
    pipeline.useEngine(engine::appLaunch(
        PythonEnvManager(platform::localDataDir(), platform::executableDir() / "scripts" / "requirements_import.txt")
            .pythonPath(),
        platform::executableDir(), sd::buildUsesCard()));
    headless::WindowRun asked;
    if (auto code = headless::maybeRunHeadless(argc, argv, launchDir, pipeline, asked)) {
        releaseModelBeforeExit(pipeline, *code, true);
        return *code;
    }

#if defined(_WIN32)
    // The Windows build is a console program (the commands print there). Started
    // from a shortcut or the Explorer, the app gets a console of its own, which
    // would stay beside the window: let it go. Started from a terminal, the
    // console belongs to the terminal too and is kept.
    {
        DWORD owners[2];
        if (GetConsoleProcessList(owners, 2) == 1) FreeConsole();
    }
#endif

    // Every Qt object is made and gone inside this call: the model is given
    // back after the window, as after a command.
    window::RunOptions options{.shot = asked.shot, .exitAfterMs = asked.exitAfterMs, .seed = asked.seed,
                               .pressControl = asked.pressControl, .pressAfterMs = asked.pressAfterMs, .typed = {}, .dropped = asked.dropped,
                               .components = asked.components, .busyCard = asked.busyCard, .crashAfterMs = asked.crashAfterMs};
    for (const auto& typed : asked.typed) options.typed.push_back({typed.control, typed.text, typed.afterMs});
    const int code = window::run(argv[0], options, pipeline);
    releaseModelBeforeExit(pipeline, code, false);
    return code;
}
