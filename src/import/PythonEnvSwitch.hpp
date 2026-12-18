#pragma once
#include "PythonEnvPlan.hpp"
#include "../job/Task.hpp"

#include <atomic>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>

// Not included here: PythonEnvManager.hpp brings <windows.h> (through
// Subprocess.hpp) and its macros into every file that owns a switch.
class PythonEnvUse;

// The change of the Python environment's state (light / cuda) asked from the
// window: PythonEnvManager::setup() on a thread of its own, with pip's last
// line for the Settings row and a cancel. No Qt: covered by domain_tests
// with stand-in Pythons. The states and the commands are in PythonEnvPlan.hpp.
class PythonEnvSwitch {
public:
    enum class State {
        Idle,
        Running,
        Done,
        Failed,
        Cancelled,
        Refused,   // an import had the environment: nothing was started or written
    };

    PythonEnvSwitch(std::filesystem::path venvBaseDir, std::filesystem::path requirementsFile);
    // Cancels a change that is running and waits for it: the sentinel is
    // already gone by then, so the next setup starts it again.
    ~PythonEnvSwitch();

    PythonEnvSwitch(const PythonEnvSwitch&)            = delete;
    PythonEnvSwitch& operator=(const PythonEnvSwitch&) = delete;

    // What runs the Python packages while they change: called on the change's
    // thread with the action that does it, which it must call exactly once.
    // The app gives one that stops what runs on those packages meanwhile (the
    // image engine). To set before the first start(); without one the action
    // runs as it is.
    using ChangeGuard = std::function<void(const std::function<void()>&)>;
    void setChangeGuard(ChangeGuard guard) { changeGuard_ = std::move(guard); }

    // Starts the change to `wanted`. false, and nothing started: a change is
    // running, or an import has the environment (state() is then Refused).
    bool start(pyenv::State wanted);
    // Kills pip at once. The wanted state stays written: the next setup (an
    // import, or another click) finishes the change.
    void cancel();

    State        state() const { return state_.load(); }
    bool         isRunning() const { return state_.load() == State::Running; }
    pyenv::State target() const { return target_.load(); }
    // pip's last line while it runs; afterwards what ended the run.
    std::string  lastLine() const;

    // What the environment's files said at the last refresh(): the wanted
    // state, the sentinel. refresh() reads them (no process is started); it
    // is also done when a change ends.
    pyenv::Situation situation() const;
    void             refresh();

private:
    void run(pyenv::State wanted, PythonEnvUse use);
    void setLine(const std::string& line);

    std::filesystem::path venvBaseDir_;
    std::filesystem::path requirementsFile_;

    std::atomic<State>       state_{State::Idle};
    std::atomic<pyenv::State> target_{pyenv::State::Light};

    ChangeGuard                 changeGuard_;
    mutable std::mutex          mutex_;
    std::string                 lastLine_;
    pyenv::Situation            situation_;

    // Last member: its thread is stopped and joined before the rest goes.
    jobs::Task task_{"python"};
};

// The row of the Settings window: what it says and what its buttons do.
namespace pyenv {

enum class RowAction {
    None,
    AskCuda,   // first click: show the sizes, start nothing
    ToCuda,    // the confirming click
    AskLight,  // first click: say what goes, start nothing
    ToLight,   // the confirming click
    Cancel,    // stop the change that is running
    Dismiss,   // leave the confirmation
};

struct SwitchRow {
    std::string text;              // the state
    std::string note;              // a second line; may be empty
    std::string primary;           // button labels; empty: no button
    std::string secondary;
    RowAction   primaryAction   = RowAction::None;
    RowAction   secondaryAction = RowAction::None;
    bool operator==(const SwitchRow&) const = default;
};

// The change a first click asked about: each way asks before it starts, since
// the packages are shared with every build of the app in that folder (QA pass 44
// saw "Back to light" uninstall at once).
enum class Asking { None, Cuda, Light };

SwitchRow switchRow(PythonEnvSwitch::State state, State target, const std::string& lastLine,
                    const Situation& files, Asking asking);

} // namespace pyenv
