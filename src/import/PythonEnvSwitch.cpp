#include "PythonEnvSwitch.hpp"
#include "../platform/ScriptProtocol.hpp"

#include "PythonEnvManager.hpp"

#include <utility>

PythonEnvSwitch::PythonEnvSwitch(std::filesystem::path venvBaseDir, std::filesystem::path requirementsFile,
                                 std::optional<pyenv::State> computer)
    : venvBaseDir_(std::move(venvBaseDir)), requirementsFile_(std::move(requirementsFile)), computer_(computer) {}

// The install is cancelled and waited for by task_, the last member.
PythonEnvSwitch::~PythonEnvSwitch() = default;

bool PythonEnvSwitch::start() {
    if (isRunning()) return false;
    task_.wait();   // the run before has ended: its thread, before the lock is asked for

    std::optional<PythonEnvUse> use = PythonEnvUse::tryAcquire();
    if (!use) {
        setLine("An import is running: it installs the packages itself.");
        state_ = State::Refused;
        return false;
    }
    setLine("Starting...");
    state_ = State::Running;
    // run() catches what it throws itself.
    task_.start([this, held = std::move(*use)](std::stop_token) mutable { run(std::move(held)); },
                [this](const failure::Failure& f) { setLine(f.userText); state_ = State::Failed; });
    return true;
}

void PythonEnvSwitch::cancel() {
    task_.cancel();
}

void PythonEnvSwitch::run(PythonEnvUse use) {
    State       end = State::Failed;
    std::string error;
    try {
        PythonEnvManager env(venvBaseDir_, requirementsFile_, computer_);
        {
            const RunControl control = task_.control();
            bool ok = false;
            const auto change = [&] {
                ok = env.setup([&](const std::string& line) {
                    if (line.empty()) return;
                    if (script_protocol::parse(line).kind == script_protocol::Kind::Error)
                        error = script_protocol::errorOf(line);
                    else setLine(line);
                }, control);
            };
            if (changeGuard_) changeGuard_(change); else change();
            end = task_.cancelRequested() ? State::Cancelled : ok ? State::Done : State::Failed;
        }
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unknown error";
    }
    if (end == State::Cancelled) setLine("Cancelled.");
    else if (end == State::Failed) setLine(error.empty() ? "The install failed: see python_env_setup.log." : error);
    refresh();
    use = PythonEnvUse();   // given back before the state says the run is over
    state_ = end;
}

void PythonEnvSwitch::setLine(const std::string& line) {
    std::lock_guard lock(mutex_);
    lastLine_ = line;
}

std::string PythonEnvSwitch::lastLine() const {
    std::lock_guard lock(mutex_);
    return lastLine_;
}

pyenv::Situation PythonEnvSwitch::situation() const {
    std::lock_guard lock(mutex_);
    return situation_;
}

void PythonEnvSwitch::refresh() {
    const pyenv::Situation read = PythonEnvManager(venvBaseDir_, requirementsFile_, computer_).situation();
    std::lock_guard lock(mutex_);
    situation_ = read;
}

namespace pyenv {

PackagesRow packagesRow(PythonEnvSwitch::State state, const std::string& lastLine, const Situation& files) {
    using S = PythonEnvSwitch::State;
    PackagesRow row;

    if (state == S::Running) {
        row.text   = "installing...";
        row.note   = lastLine;
        row.button = "Cancel";
        row.action = RowAction::Cancel;
        return row;
    }
    // What ended the last install, when it did not end well.
    const std::string ended = (state == S::Failed || state == S::Cancelled || state == S::Refused)
                            ? lastLine : std::string();
    const std::string forCard = files.wanted == State::Cuda
        ? " With the CUDA packages for the graphics card: " + std::string(kCudaDownloadGb) + " GB to download."
        : std::string();

    if (upToDate(files)) {
        row.text = files.wanted == State::Cuda ? "installed, with CUDA for the graphics card" : "installed";
        row.note = ended;
        return row;
    }
    row.action = RowAction::Install;
    if (!files.installed && !files.unfinished) {
        row.text   = "not installed yet";
        row.note   = ended.empty() ? "The first import installs them." + forCard : ended;
        row.button = "Install";
    } else if (!files.installed) {
        row.text   = "install not finished";
        row.note   = ended.empty() ? "The next import finishes it." : ended + " The next import finishes it.";
        row.button = "Install";
    } else {
        // Other versions than the app's, or the light packages where the
        // card's are due.
        row.text   = "to update";
        row.note   = ended.empty() ? "The next import updates them." + forCard : ended;
        row.button = "Update";
    }
    return row;
}

} // namespace pyenv
