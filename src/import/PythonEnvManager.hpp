#pragma once
#include "PythonEnvPlan.hpp"
#include "../platform/Subprocess.hpp"

#include <atomic>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <vector>

// Manages a dedicated Python virtual environment for model export.
// The venv lives at <baseDir>/python_env/ and is created on first use.
// A sentinel file (.setup_complete) records the requirements signature so
// subsequent launches skip setup only when the requested packages match AND the
// venv still works: a venv outlives the Python it was built from (distro upgrade,
// uninstall), and a sentinel alone would then skip setup forever.
//
// Which packages it holds is the computer's (PythonEnvPlan.hpp): the light
// ones, or the CUDA ones on Windows with an NVIDIA card. The ones that were
// installed are on the second line of the sentinel. setup() brings the
// environment to the computer's, whatever an earlier setup left.
class PythonEnvUse;

class PythonEnvManager {
public:
    using LogFn = std::function<void(const std::string&)>;

    // `computer`: the packages of this computer (pyenv::stateOf). None: read
    // from the card when first needed; the tests give it.
    explicit PythonEnvManager(const std::filesystem::path& baseDir,
                               std::filesystem::path requirementsFile,
                               std::optional<pyenv::State> computer = {});

    // The system Pythons a venv may be built from: 3.11, 3.12.
    static bool supportedVersion(int major, int minor);

    // True iff the venv sentinel matches the current requirements file, the
    // state it names is the wanted one, and the venv's own Python starts and
    // can locate its packages (one short subprocess).
    bool isReady() const;

    // The state setup() brings the environment to: the computer's, and CUDA
    // for as long as the environment holds it (pyenv::wantedFor).
    pyenv::State wantedState() const;
    // The state the last finished setup installed; none when no setup finished.
    std::optional<pyenv::State> installedState() const;
    // What the files say: the wanted state, the sentinel against the pins file.
    // Two small files and the pins file are read; no process is started.
    pyenv::Situation situation() const;

    // Create the venv and pip-install requirements (blocking — call from a
    // background thread). logFn receives status lines for display in the UI.
    // Returns true on success. An existing venv that no longer works is rebuilt
    // from scratch (`venv --clear`); one that is merely out of date or was
    // interrupted mid-install is updated in place. A change of state uninstalls
    // packages first: the sentinel is removed before, so that a change that is
    // interrupted is never taken for a finished environment.
    //
    // `control` makes it cancellable (see RunControl): when cancel is set the
    // running command is killed and setup() returns false without writing the
    // sentinel, so the next setup resumes on the half-installed venv.
    bool setup(LogFn logFn, const RunControl& control = {});

    // Path to the venv's python binary (platform-correct).
    std::filesystem::path pythonPath() const;

    // First line of the sentinel for the current requirements file.
    std::string requirementsSignature() const;

    // Deletes the folders pip left behind in this environment's site-packages
    // (pyenv::isPipLeftover) and returns their names. Only direct children,
    // only real folders (a link is left alone), only when the environment's
    // pyvenv.cfg is there. A folder that cannot be deleted is not an error:
    // it is not in the result, and the next setup tries again. To call when no
    // pip is running in the environment: during an uninstall pip needs its copy.
    std::vector<std::string> removePipLeftovers() const;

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
    mutable std::optional<pyenv::State> computer_;   // read once, when first needed
    std::filesystem::path logPath_; // full log written here for post-mortem inspection
};

// One user of the environment at a time in this process: an import (its setup
// and its export, which runs the environment's Python) or a change of state
// (which uninstalls packages under it). Held for as long as the object lives.
// Another process is not seen: the headless flag and the window are not to be
// run together.
class PythonEnvUse {
public:
    PythonEnvUse() = default;                       // holds nothing
    ~PythonEnvUse();
    PythonEnvUse(PythonEnvUse&& other) noexcept;
    PythonEnvUse& operator=(PythonEnvUse&& other) noexcept;
    PythonEnvUse(const PythonEnvUse&)            = delete;
    PythonEnvUse& operator=(const PythonEnvUse&) = delete;

    // The environment, or nothing when it is in use.
    static std::optional<PythonEnvUse> tryAcquire();
    // The same, waiting for it. Nothing when `cancel` is set first.
    static std::optional<PythonEnvUse> acquire(const std::atomic<bool>& cancel);

    bool held() const { return held_; }

private:
    bool held_ = false;
};
