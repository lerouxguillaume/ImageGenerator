#include "PythonEnvSwitch.hpp"
#include "../platform/ScriptProtocol.hpp"

#include "PythonEnvManager.hpp"

#include <utility>

PythonEnvSwitch::PythonEnvSwitch(std::filesystem::path venvBaseDir, std::filesystem::path requirementsFile)
    : venvBaseDir_(std::move(venvBaseDir)), requirementsFile_(std::move(requirementsFile)) {}

// The change is cancelled and waited for by task_, the last member.
PythonEnvSwitch::~PythonEnvSwitch() = default;

bool PythonEnvSwitch::start(pyenv::State wanted) {
    if (isRunning()) return false;
    task_.wait();   // the run before has ended: its thread, before the lock is asked for

    std::optional<PythonEnvUse> use = PythonEnvUse::tryAcquire();
    if (!use) {
        setLine("An import is running: change the packages when it has ended.");
        state_ = State::Refused;
        return false;
    }
    target_ = wanted;
    setLine("Starting...");
    state_ = State::Running;
    // run() catches what it throws itself.
    task_.start([this, wanted, held = std::move(*use)](std::stop_token) mutable { run(wanted, std::move(held)); },
                [this](const failure::Failure& f) { setLine(f.userText); state_ = State::Failed; });
    return true;
}

void PythonEnvSwitch::cancel() {
    task_.cancel();
}

void PythonEnvSwitch::run(pyenv::State wanted, PythonEnvUse use) {
    State       end = State::Failed;
    std::string error;
    try {
        PythonEnvManager env(venvBaseDir_, requirementsFile_);
        if (!env.setWantedState(wanted)) {
            error = "Could not write the wanted state in the environment's folder.";
        } else {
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
                    const Situation& files, Asking asking) {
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
    if (asking == Asking::Light) {
        row.text = "go back to the light packages?";
        row.note = "The CUDA packages are removed: coming back to them downloads "
                 + std::string(kCudaDownloadGb) + " GB again.";
        row.primary   = "Confirm, back to light";
        row.secondary = "Not now";
        row.primaryAction   = RowAction::ToLight;
        row.secondaryAction = RowAction::Dismiss;
        return row;
    }
    if (asking == Asking::Cuda) {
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
            row.text    = "CUDA (a LoRA can be trained)";
            row.primary = "Back to light";
            row.primaryAction = RowAction::AskLight;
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
    row.secondaryAction = RowAction::AskLight;
    return row;
}

} // namespace pyenv
