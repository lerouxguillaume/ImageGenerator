#include "PythonEnvSwitch.hpp"

#include "PythonEnvManager.hpp"

#include <utility>

PythonEnvSwitch::PythonEnvSwitch(std::filesystem::path venvBaseDir, std::filesystem::path requirementsFile)
    : venvBaseDir_(std::move(venvBaseDir)), requirementsFile_(std::move(requirementsFile)) {}

PythonEnvSwitch::~PythonEnvSwitch() {
    cancel();
    if (thread_.joinable()) thread_.join();
}

bool PythonEnvSwitch::start(pyenv::State wanted) {
    if (isRunning()) return false;
    if (thread_.joinable()) thread_.join();   // the run before has ended

    std::optional<PythonEnvUse> use = PythonEnvUse::tryAcquire();
    if (!use) {
        setLine("An import is running: change the packages when it has ended.");
        state_ = State::Refused;
        return false;
    }
    cancelRequested_ = false;
    target_          = wanted;
    setLine("Starting...");
    state_  = State::Running;
    thread_ = std::jthread([this, wanted, held = std::move(*use)]() mutable { run(wanted, std::move(held)); });
    return true;
}

void PythonEnvSwitch::cancel() {
    cancelRequested_ = true;
    std::lock_guard lock(mutex_);
    if (active_) active_->kill();
}

void PythonEnvSwitch::run(pyenv::State wanted, PythonEnvUse use) {
    State       end = State::Failed;
    std::string error;
    try {
        PythonEnvManager env(venvBaseDir_, requirementsFile_);
        if (!env.setWantedState(wanted)) {
            error = "Could not write the wanted state in the environment's folder.";
        } else {
            RunControl control;
            control.cancel    = &cancelRequested_;
            control.onProcess = [this](const std::shared_ptr<Subprocess>& sub) {
                std::lock_guard lock(mutex_);
                active_ = sub;
                if (sub && cancelRequested_) sub->kill();
            };
            const bool ok = env.setup([&](const std::string& line) {
                if (line.empty()) return;
                if (line.rfind("ERROR:", 0) == 0) error = line.substr(6);
                else setLine(line);
            }, control);
            end = cancelRequested_ ? State::Cancelled : ok ? State::Done : State::Failed;
        }
    } catch (const std::exception& e) {
        error = e.what();
    } catch (...) {
        error = "unknown error";
    }
    if (end == State::Cancelled) setLine("Cancelled.");
    else if (end == State::Failed) setLine(error.empty() ? "The change failed: see python_env_setup.log." : error);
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
    const pyenv::Situation read = PythonEnvManager(venvBaseDir_, requirementsFile_).situation();
    std::lock_guard lock(mutex_);
    situation_ = read;
}

namespace pyenv {

SwitchRow switchRow(PythonEnvSwitch::State state, State target, const std::string& lastLine,
                    const Situation& files, bool confirming) {
    using S = PythonEnvSwitch::State;
    const std::string install = "Install CUDA packages (" + std::string(kCudaDownloadGb) + " GB)";
    SwitchRow row;

    if (state == S::Running) {
        row.text    = target == State::Cuda ? "changing to CUDA..." : "changing back to light...";
        row.note    = lastLine;
        row.primary = "Cancel";
        row.primaryAction = RowAction::Cancel;
        return row;
    }
    if (confirming) {
        row.text = "install the CUDA packages?";
        row.note = std::string(kCudaDownloadGb) + " GB to download, " + std::string(kCudaExtraDiskGb)
                 + " GB more on disk. A few minutes.";
        row.primary   = "Confirm install";
        row.secondary = "Not now";
        row.primaryAction   = RowAction::ToCuda;
        row.secondaryAction = RowAction::Dismiss;
        return row;
    }

    // What ended the last change, when it did not end well.
    const std::string ended = (state == S::Failed || state == S::Cancelled || state == S::Refused)
                            ? lastLine : std::string();

    if (upToDate(files)) {
        if (files.wanted == State::Cuda) {
            row.text    = "CUDA (imports are checked on the card)";
            row.primary = "Back to light";
            row.primaryAction = RowAction::ToLight;
        } else {
            row.text    = "light";
            row.primary = install;
            row.primaryAction = RowAction::AskCuda;
        }
        row.note = ended;
        return row;
    }
    if (!files.installed && !files.switchUsed) {
        // Never set up, or a first setup that did not finish.
        row.text    = "not installed yet";
        row.note    = ended.empty() ? "The light packages are installed at the first import." : ended;
        row.primary = install;
        row.primaryAction = RowAction::AskCuda;
        return row;
    }
    // A change that did not finish, or packages installed from other pins.
    row.text = "change to " + std::string(files.wanted == State::Cuda ? "CUDA" : "light") + " not finished";
    row.note = ended.empty() ? "The next import finishes it." : ended + " The next import finishes it.";
    row.primary   = install;
    row.secondary = "Back to light";
    row.primaryAction   = RowAction::AskCuda;
    row.secondaryAction = RowAction::ToLight;
    return row;
}

} // namespace pyenv
