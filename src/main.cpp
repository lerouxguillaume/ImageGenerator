#include "app.hpp"
#include "headless/GoldenRun.hpp"
#include "managers/Logger.hpp"
#include "portraits/PortraitGeneratorAi.hpp"

#include <csignal>
#include <exception>
#include <filesystem>
#include <onnxruntime_cxx_api.h>
#include <optional>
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

std::filesystem::path executableDir() {
#if defined(_WIN32)
    char buffer[MAX_PATH];
    GetModuleFileNameA(NULL, buffer, MAX_PATH);
    return std::filesystem::path(buffer).parent_path();
#elif defined(__APPLE__)
    char buffer[PATH_MAX];
    uint32_t size = sizeof(buffer);
    if (_NSGetExecutablePath(buffer, &size) != 0) {
        throw std::runtime_error("Cannot get executable path");
    }
    return std::filesystem::path(buffer).parent_path();
#else // Linux/Unix
    char buffer[4096];
    ssize_t len = ::readlink("/proc/self/exe", buffer, sizeof(buffer)-1);
    if (len <= 0) throw std::runtime_error("Cannot get executable path");
    buffer[len] = '\0';
    return std::filesystem::path(buffer).parent_path();
#endif
}

const char* getSignalName(int sig) {
    if (sig == SIGSEGV) return "SIGSEGV";
    if (sig == SIGABRT) return "SIGABRT";
    if (sig == SIGFPE)  return "SIGFPE";
    return "unknown signal";
}

void onSignal(int sig) {
    Logger::error("Crash: " + std::string(getSignalName(sig)));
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

// The model cache is static. Left to static destruction, its sessions are freed
// after the CUDA runtime has shut down, which throws ("driver shutting down")
// and turns a successful run into exit code 1. Free it while CUDA is alive.
//
// After a failed inference call (out of GPU memory) the release itself can throw
// from inside ONNX Runtime's own destructors ("CUDA failure 2 ... cudaFreeHost"),
// which no catch here can stop: the process ended on "Unhandled exception". In
// that case nothing is released and the process leaves at once; the system frees
// the memory, and the static cache is not destroyed either.
void releaseModelBeforeExit(int exitCode) {
    if (PortraitGeneratorAi::inferenceFailureSeen()) {
        Logger::info("Exit after a GPU error: the model is not released, the process ends now.");
        std::_Exit(exitCode);
    }
    try {
        PortraitGeneratorAi::releaseLoadedModel();
    } catch (const std::exception& e) {
        Logger::error("Releasing the model at exit failed: " + std::string(e.what()));
    }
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

}  // namespace

int main(int argc, char** argv) {
#if defined(_WIN32)
    const ConsoleUtf8 consoleUtf8;
#endif
    std::filesystem::current_path(executableDir());
    Logger::init("Image_generator.log");

    std::set_terminate(onTerminate);
    std::signal(SIGSEGV, onSignal);
    std::signal(SIGABRT, onSignal);
    std::signal(SIGFPE,  onSignal);

    // Golden-run harness: if invoked with --headless-generate, run one scripted
    // generation and exit without opening the GUI. Returns std::nullopt in the
    // normal case so the app runs as usual.
    if (auto code = headless::maybeRunHeadless(argc, argv)) {
        releaseModelBeforeExit(*code);
        return *code;
    }

#if defined(_WIN32)
    // The Windows build is a console program (headless runs print there). Started
    // from a shortcut or the Explorer, the app gets a console of its own, which
    // covered the window during imports: let it go. Started from a terminal, the
    // console belongs to the terminal too and is kept.
    {
        DWORD owners[2];
        if (GetConsoleProcessList(owners, 2) == 1) FreeConsole();
    }
#endif

    try {
        App app;
        app.run();
    }
    catch (const Ort::Exception& e) {
        Logger::error("[ORT ERROR]: " + std::string(e.what()));
    }
    catch (const std::exception& e) {
        Logger::error("[STD ERROR]: " + std::string(e.what()));
    }
    catch (...) {
        Logger::error("[UNKNOWN ERROR] Unhandled exception occurred");
    }

    releaseModelBeforeExit(0);
    return 0;
}
