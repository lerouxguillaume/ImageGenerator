#pragma once
#include "Subprocess.hpp"

#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

// Manages a dedicated Python virtual environment for model export.
// The venv lives at <baseDir>/python_env/ and is created on first use.
// A sentinel file (.setup_complete) records the requirements signature so
// subsequent launches skip setup only when the requested packages match AND the
// venv still works: a venv outlives the Python it was built from (distro upgrade,
// uninstall), and a sentinel alone would then skip setup forever.
class PythonEnvManager {
public:
    using LogFn = std::function<void(const std::string&)>;

    explicit PythonEnvManager(const std::filesystem::path& baseDir,
                               std::filesystem::path requirementsFile);

    // The system Pythons a venv may be built from: 3.10, 3.11, 3.12.
    static bool supportedVersion(int major, int minor);

    // True iff the venv sentinel matches the current requirements file and the
    // venv's own Python starts and can locate its packages (one short subprocess).
    bool isReady() const;

    // Create the venv and pip-install requirements (blocking — call from a
    // background thread). logFn receives status lines for display in the UI.
    // Returns true on success. An existing venv that no longer works is rebuilt
    // from scratch (`venv --clear`); one that is merely out of date or was
    // interrupted mid-install is updated in place.
    //
    // `control` makes it cancellable (see RunControl): when cancel is set the
    // running command is killed and setup() returns false without writing the
    // sentinel, so the next setup resumes on the half-installed venv.
    bool setup(LogFn logFn, const RunControl& control = {});

    // Path to the venv's python binary (platform-correct).
    std::filesystem::path pythonPath() const;

    // First line of the sentinel for the current requirements file.
    std::string requirementsSignature() const;

private:
    // Find a usable system Python to bootstrap the venv.
    static std::vector<std::string> findSystemPython();

    // Run a command, forwarding output to logFn and optionally to a log file.
    // Returns its exit code, or kRunLaunchFailed / kRunCancelled.
    static int runCommand(const std::vector<std::string>& args, LogFn logFn,
                          std::ofstream* logFile = nullptr,
                          const RunControl& control = {});

    // Run the venv's Python with `-c code`; true iff it starts and exits 0.
    bool probe(const std::string& code) const;
    bool pythonStarts() const;     // the interpreter itself runs
    bool packagesVisible() const;  // ...and sees the installed packages

    std::filesystem::path venvDir_;
    std::filesystem::path requirementsFile_;
    std::filesystem::path sentinelPath_;
    std::filesystem::path logPath_; // full log written here for post-mortem inspection
};
