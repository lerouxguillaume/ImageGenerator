#include "PythonEnvManager.hpp"
#include "../platform/AtomicFile.hpp"
#include "../platform/Subprocess.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <thread>
#include <utility>

// ── One user at a time ────────────────────────────────────────────────────────

static std::atomic<bool> g_envInUse{false};

PythonEnvUse::~PythonEnvUse() {
    if (held_) g_envInUse.store(false);
}

PythonEnvUse::PythonEnvUse(PythonEnvUse&& other) noexcept : held_(std::exchange(other.held_, false)) {}

PythonEnvUse& PythonEnvUse::operator=(PythonEnvUse&& other) noexcept {
    if (this != &other) {
        if (held_) g_envInUse.store(false);
        held_ = std::exchange(other.held_, false);
    }
    return *this;
}

std::optional<PythonEnvUse> PythonEnvUse::tryAcquire() {
    bool expected = false;
    if (!g_envInUse.compare_exchange_strong(expected, true)) return std::nullopt;
    PythonEnvUse use;
    use.held_ = true;
    return use;
}

std::optional<PythonEnvUse> PythonEnvUse::acquire(const std::atomic<bool>& cancel) {
    while (!cancel.load()) {
        if (auto use = tryAcquire()) return use;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return std::nullopt;
}

PythonEnvManager::PythonEnvManager(const std::filesystem::path& baseDir,
                                   std::filesystem::path requirementsFile)
    : venvDir_(baseDir / "python_env")
    , requirementsFile_(std::move(requirementsFile))
    , sentinelPath_(venvDir_ / ".setup_complete")
    , statePath_(venvDir_ / ".state")
    , logPath_(baseDir / "python_env_setup.log")
{}

static std::string readAll(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

pyenv::State PythonEnvManager::wantedState() const {
    return pyenv::wantedFromText(readAll(statePath_));
}

bool PythonEnvManager::setWantedState(pyenv::State state) {
    std::error_code ec;
    std::filesystem::create_directories(venvDir_, ec);
    // Never cut: an empty file is read as "no state" (C3).
    return platform::writeFileAtomic(statePath_, std::string(pyenv::stateId(state)) + "\n");
}

std::optional<pyenv::State> PythonEnvManager::installedState() const {
    const auto sentinel = pyenv::parseSentinel(readAll(sentinelPath_));
    if (!sentinel) return std::nullopt;
    return sentinel->installed;
}

pyenv::Situation PythonEnvManager::situation() const {
    std::error_code ec;
    pyenv::Situation s;
    s.wanted     = wantedState();
    s.switchUsed = std::filesystem::exists(statePath_, ec);
    if (const auto sentinel = pyenv::parseSentinel(readAll(sentinelPath_))) {
        s.installed   = sentinel->installed;
        s.pinsCurrent = std::filesystem::is_regular_file(requirementsFile_, ec)
                     && pyenv::signatureCurrent(sentinel->signature, readAll(requirementsFile_));
    }
    return s;
}

bool PythonEnvManager::isReady() const {
    if (!pyenv::upToDate(situation())) return false;
    // The sentinel only says setup once finished. The venv breaks afterwards when
    // its base Python goes away: a dangling bin/python3 symlink, a python.exe
    // whose home was uninstalled, or a symlink now resolving to a newer minor
    // version that does not look in the old lib/pythonX.Y/site-packages.
    return packagesVisible();
}

bool PythonEnvManager::probe(const std::string& code) const {
    std::error_code ec;
    const std::filesystem::path py = pythonPath();
    if (!std::filesystem::exists(py, ec)) return false;   // also false for a dangling symlink
    Subprocess sub;
    if (!sub.start({py.string(), "-c", code})) return false;
    std::string line;
    while (sub.readLine(line)) {}                          // drain so the child can exit
    return sub.wait() == 0;
}

bool PythonEnvManager::pythonStarts() const {
    return probe("import sys");
}

bool PythonEnvManager::packagesVisible() const {
    // find_spec locates the package without importing it (importing torch takes
    // seconds). torch is the anchor: every export needs it, and it is only
    // findable when the interpreter looks in this venv's site-packages.
    // No double quotes in the code: see Subprocess' Windows quoting.
    return probe("import importlib.util, sys; "
                 "sys.exit(0 if importlib.util.find_spec('torch') else 1)");
}

std::filesystem::path PythonEnvManager::pythonPath() const {
#ifdef _WIN32
    return venvDir_ / "Scripts" / "python.exe";
#else
    return venvDir_ / "bin" / "python3";
#endif
}

std::string PythonEnvManager::requirementsSignature() const {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(requirementsFile_, ec)) return {};
    return pyenv::pinsSignature(readAll(requirementsFile_));
}

std::vector<std::string> PythonEnvManager::removePipLeftovers() const {
    namespace fs = std::filesystem;
    std::vector<std::string> removed;
    std::error_code ec;
    if (!fs::exists(venvDir_ / "pyvenv.cfg", ec)) return removed;

    // Windows: Lib/site-packages. Elsewhere: lib/pythonX.Y/site-packages.
    std::vector<fs::path> sitePackages;
#ifdef _WIN32
    sitePackages.push_back(venvDir_ / "Lib" / "site-packages");
#else
    for (fs::directory_iterator it(venvDir_ / "lib", ec), end; !ec && it != end; it.increment(ec))
        if (it->path().filename().string().rfind("python", 0) == 0)
            sitePackages.push_back(it->path() / "site-packages");
#endif

    for (const fs::path& dir : sitePackages) {
        std::vector<fs::path> leftovers;
        ec.clear();
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
            const fs::file_status status = it->symlink_status(ec);
            if (ec) { ec.clear(); continue; }
            if (!fs::is_directory(status)) continue;          // a link is not followed
            if (pyenv::isPipLeftover(it->path().filename().string())) leftovers.push_back(it->path());
        }
        for (const fs::path& leftover : leftovers) {
            ec.clear();
            fs::remove_all(leftover, ec);
            if (!ec) removed.push_back(leftover.filename().string());
        }
    }
    return removed;
}

// ── System Python discovery ───────────────────────────────────────────────────

static std::string commandDisplay(const std::vector<std::string>& args) {
    std::string out;
    for (const auto& a : args) {
        if (!out.empty()) out += " ";
        out += a;
    }
    return out;
}

static bool parsePythonVersion(const std::string& line, int& major, int& minor) {
    const std::string prefix = "Python ";
    const size_t pos = line.find(prefix);
    if (pos == std::string::npos) return false;

    size_t i = pos + prefix.size();
    auto parsePart = [&](int& value) {
        if (i >= line.size() || !std::isdigit(static_cast<unsigned char>(line[i])))
            return false;
        value = 0;
        while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) {
            value = value * 10 + (line[i] - '0');
            ++i;
        }
        return true;
    };

    if (!parsePart(major)) return false;
    if (i >= line.size() || line[i] != '.') return false;
    ++i;
    return parsePart(minor);
}

static bool isSupportedPython(const std::vector<std::string>& command) {
    std::vector<std::string> args = command;
    args.push_back("--version");

    Subprocess sub;
    if (!sub.start(args)) return false;

    std::string line;
    std::string versionLine;
    while (sub.readLine(line)) {
        if (versionLine.empty() && !line.empty()) versionLine = line;
    }
    if (sub.wait() != 0) return false;

    int major = 0;
    int minor = 0;
    if (!parsePythonVersion(versionLine, major, minor)) return false;

    return PythonEnvManager::supportedVersion(major, minor);
}

bool PythonEnvManager::supportedVersion(int major, int minor) {
    // 3.11 and 3.12 on every platform. The pinned packages were checked with
    // 3.12; torch and accelerate of that set have no 3.10 version (3.10 was
    // accepted until the pins of 2026-12-08). From 3.13 nothing was ever
    // exported: the matching tokenizers range had no wheels on Windows and the
    // dependency resolution could leave the CLIP weights on the meta device.
    return major == 3 && minor >= 11 && minor <= 12;
}

#ifdef _WIN32
static bool containsCommand(const std::vector<std::vector<std::string>>& commands,
                            const std::vector<std::string>& command) {
    return std::find(commands.begin(), commands.end(), command) != commands.end();
}

// Returns true for Windows Store App Execution Aliases.
// These live in %LOCALAPPDATA%\Microsoft\WindowsApps\ and are special stubs
// that only work when launched from Explorer or the shell.  CreateProcess with
// pipe redirection fails with WinError 6 (invalid handle) on them.
static bool isAppExecutionAlias(const std::string& path) {
    return path.find("Microsoft\\WindowsApps") != std::string::npos
        || path.find("Microsoft/WindowsApps")  != std::string::npos;
}

// Returns every resolved path for cmd from `where`, in PATH order.
static std::vector<std::string> whereAll(const std::string& cmd) {
    Subprocess sub;
    if (!sub.start({"where", cmd})) return {};
    std::vector<std::string> results;
    std::string line;
    while (sub.readLine(line)) {
        // strip trailing whitespace / CR
        while (!line.empty() && (line.back() == ' ' || line.back() == '\r'))
            line.pop_back();
        if (!line.empty()) results.push_back(line);
    }
    sub.wait();
    return results;
}
#endif

std::vector<std::string> PythonEnvManager::findSystemPython() {
#ifdef _WIN32
    static const std::array<const char*, 2> directCandidates{"python", "python3"};
    for (const char* cmd : directCandidates) {
        for (const auto& fullPath : whereAll(cmd)) {
            if (isAppExecutionAlias(fullPath)) continue; // skip Store stub
            std::vector<std::string> command{fullPath};
            if (isSupportedPython(command)) return command;
        }
    }

    static const std::array<const char*, 3> pyVersions{"-3.12", "-3.11", ""};
    std::vector<std::vector<std::string>> pyCommands;
    pyCommands.push_back({"py"});
    for (const auto& pyPath : whereAll("py")) {
        if (!isAppExecutionAlias(pyPath))
            pyCommands.push_back({pyPath});
    }
    for (const char* pyPath : {"C:\\Windows\\py.exe", "C:\\Windows\\System32\\py.exe"}) {
        std::vector<std::string> command{pyPath};
        if (!containsCommand(pyCommands, command))
            pyCommands.push_back(command);
    }

    for (const auto& pyCommand : pyCommands) {
        for (const char* version : pyVersions) {
            std::vector<std::string> command = pyCommand;
            if (*version) command.push_back(version);
            if (isSupportedPython(command)) return command;
        }
    }
    return {};
#else
    static const std::array<const char*, 2> candidates{"python3", "python"};
    for (const char* cmd : candidates) {
        std::vector<std::string> command{cmd};
        if (isSupportedPython(command)) return command;
    }
    return {};
#endif
}

// ── Command runner ────────────────────────────────────────────────────────────

int PythonEnvManager::runCommand(const std::vector<std::string>& args,
                                  LogFn logFn,
                                  std::ofstream* logFile,
                                  const RunControl& control) {
    std::string cmdStr;
    for (const auto& a : args) cmdStr += a + " ";
    if (logFn)   logFn("$ " + cmdStr);
    if (logFile) *logFile << "$ " << cmdStr << "\n";

    const int code = runToCompletion(args, [&](const std::string& line) {
        if (logFn)   logFn(line);
        if (logFile) *logFile << line << "\n";
    }, control);

    if (code == kRunLaunchFailed || code == kRunCancelled) {
        const std::string msg = code == kRunCancelled ? std::string("Cancelled.")
                                                      : "Failed to launch: " + args[0];
        if (logFn)   logFn(msg);
        if (logFile) *logFile << msg << "\n\n";
        return code;
    }
    const std::string exitMsg = "Exit code: " + std::to_string(code);
    if (logFn)   logFn(exitMsg);
    if (logFile) *logFile << exitMsg << "\n\n";
    return code;
}

// ── Setup ─────────────────────────────────────────────────────────────────────

bool PythonEnvManager::setup(LogFn logFn, const RunControl& control) {
    if (isReady()) return true;
    if (control.cancelled()) return false;

    // Read before anything is touched: a rebuild empties the venv folder.
    pyenv::Situation sit = situation();

    std::filesystem::create_directories(venvDir_.parent_path());
    std::ofstream logFile(logPath_, std::ios::app);
    // Written through line by line: setup takes minutes (pip), and a buffered
    // file stayed empty until the end, so it could not be followed meanwhile.
    logFile << std::unitbuf;

    auto log = [&](const std::string& msg) {
        if (logFn)   logFn(msg);
        if (logFile) logFile << msg << "\n";
    };

    log("=== Python environment setup ===");
    log("Venv dir:     " + venvDir_.string());
    log("Requirements: " + requirementsFile_.string());
    log("State:        " + std::string(pyenv::stateId(sit.wanted)) + " wanted, "
        + (sit.installed ? std::string(pyenv::stateId(*sit.installed)) : std::string("none")) + " installed");
    log("Log file:     " + logPath_.string());

    const std::vector<std::string> sysPython = findSystemPython();
    if (sysPython.empty()) {
        log("ERROR:Supported Python not found.");
        log("Install Python 3.11 or 3.12 from https://www.python.org/downloads/");
        log("Python 3.10 and older, and 3.13+, are not supported by this export environment.");
        log("(Do NOT use the Microsoft Store version — it cannot be used from this app.)");
        return false;
    }
    log("Python: " + commandDisplay(sysPython));

    std::vector<std::string> versionArgs = sysPython;
    versionArgs.push_back("--version");
    runCommand(versionArgs, logFn, &logFile, control);

    // A venv that exists but no longer works is rebuilt from an empty directory:
    // creating over it would keep the dead lib/pythonX.Y tree (several GB) and
    // does not reliably replace a dangling interpreter link. "No longer works" =
    // its Python does not start, or setup once completed (sentinel present) and
    // the packages are no longer visible. A venv that is only out of date
    // (requirements changed) or half-installed (no sentinel yet, Python fine) is
    // updated in place so pip can reuse what is there.
    std::error_code ec;
    // pyvenv.cfg, not the folder: asking for a state before the first setup
    // makes the folder, with the wanted-state file alone in it.
    const bool venvExists = std::filesystem::exists(venvDir_ / "pyvenv.cfg", ec);
    const bool broken = venvExists
        && (!pythonStarts()
            || (std::filesystem::exists(sentinelPath_, ec) && !packagesVisible()));
    if (broken)
        log("Existing Python environment is broken (its Python is missing or no longer "
            "finds the installed packages) - rebuilding it from scratch.");

    log(std::string(venvExists && !broken ? "Updating the virtual environment at: "
                                          : "Creating virtual environment at: ")
        + venvDir_.string());
    std::vector<std::string> venvArgs = sysPython;
    venvArgs.insert(venvArgs.end(), {"-m", "venv"});
    if (broken) venvArgs.push_back("--clear");
    venvArgs.push_back(venvDir_.string());
    // A cancelled step is not an error to report: no sentinel is written, so
    // the next setup carries on from the half-installed venv.
    if (runCommand(venvArgs, logFn, &logFile, control) != 0) {
        if (!control.cancelled())
            log("ERROR:Failed to create virtual environment (see " + logPath_.filename().string() + ").");
        return false;
    }

    // `venv --clear` took the wanted state with the rest: write it back. What
    // was installed is gone too, so the setup is a first one.
    if (broken) {
        if (sit.switchUsed && !setWantedState(sit.wanted)) {
            log("ERROR:Could not write " + statePath_.string());
            return false;
        }
        sit.installed.reset();
        sit.pinsCurrent = false;
        sit.switchUsed  = false;
    }

    // The CUDA state installs the versions of the pins file: without them
    // nothing is touched.
    const std::optional<pyenv::Pins> pins = pyenv::parsePins(readAll(requirementsFile_));
    if (sit.wanted == pyenv::State::Cuda && !pins) {
        log("ERROR:The CUDA state needs exact torch and onnxruntime versions in "
            + requirementsFile_.string());
        return false;
    }
    // The constraints file comes with the pins file (the app's scripts folder).
    const std::filesystem::path constraintsPath =
        requirementsFile_.parent_path() / pyenv::kConstraintsFileName;
    const bool constraintsThere = std::filesystem::is_regular_file(constraintsPath, ec);
    if (!constraintsThere)
        log("No " + constraintsPath.filename().string() + " beside the pins file: the packages it "
            "does not name are installed at their latest versions.");
    const std::string constraintsFile = constraintsThere ? constraintsPath.string() : std::string{};
    const std::vector<std::vector<std::string>> commands =
        pyenv::pipCommands(sit, pins.value_or(pyenv::Pins{}), requirementsFile_.string(), constraintsFile);

    const std::string pip = pythonPath().string();
    log(constraintsThere ? "Setting pip to its pinned version..." : "Upgrading pip...");
    {
        std::vector<std::string> args{pip, "-m", "pip"};
        const std::vector<std::string> self = pyenv::pipSelfCommand(constraintsFile);
        args.insert(args.end(), self.begin(), self.end());
        runCommand(args, logFn, &logFile, control);
    }
    if (control.cancelled()) return false;

    // Before anything is removed: can pip get what it will install? If not,
    // the packages stay as they are and the wanted state goes back to the
    // installed one, so the environment is the one of before the change.
    const std::vector<std::vector<std::string>> checks = pyenv::checkCommands(sit, commands);
    if (!checks.empty())
        log("Checking that pip can get the packages, before anything is removed...");
    for (const std::vector<std::string>& check : checks) {
        std::vector<std::string> args{pip, "-m", "pip"};
        args.insert(args.end(), check.begin(), check.end());
        const int code = runCommand(args, logFn, &logFile, control);
        if (control.cancelled()) return false;
        if (code == 0) continue;
        if (const auto back = pyenv::wantedAfterFailedCheck(sit); back && !setWantedState(*back))
            log("Could not write " + statePath_.string());
        log("ERROR:Nothing was changed: pip could not get the packages (see "
            + logPath_.filename().string() + ").");
        return false;
    }

    // From the first uninstall to the last install the environment is in no
    // state: without a sentinel the next setup starts the change again.
    if (pyenv::swapsPackages(commands)) {
        std::filesystem::remove(sentinelPath_, ec);
        log(sit.wanted == pyenv::State::Cuda
                ? "Changing to the CUDA packages (about 2.1 GB to download the first time)..."
                : "Changing back to the light packages...");
    } else {
        log("Installing packages (first run — may take several minutes)...");
    }
    for (const std::vector<std::string>& command : commands) {
        std::vector<std::string> args{pip, "-m", "pip"};
        args.insert(args.end(), command.begin(), command.end());
        if (runCommand(args, logFn, &logFile, control) != 0) {
            if (!control.cancelled())
                log("ERROR:Package installation failed (see " + logPath_.filename().string() + ").");
            return false;
        }
        if (control.cancelled()) return false;
    }

    // Every command has ended well: what pip left of the packages it replaced
    // can go. Not after a failure or a cancel, where pip may not be done with it.
    if (const std::vector<std::string> removed = removePipLeftovers(); !removed.empty()) {
        std::string names;
        for (const std::string& name : removed) names += (names.empty() ? "" : ", ") + name;
        log("Removed what pip left behind in site-packages: " + names);
    }

    std::ofstream sentinel(sentinelPath_, std::ios::binary);
    sentinel << pyenv::sentinelText(requirementsSignature(), sit.wanted);
    log("Python environment ready (" + std::string(pyenv::stateId(sit.wanted)) + " state).");
    return true;
}
