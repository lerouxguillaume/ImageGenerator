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

// The install of the Python packages asked from the window (the Settings
// page, when they are missing or not the app's any more):
// PythonEnvManager::setup() on a thread of its own, with pip's last line for
// the Settings row and a cancel. No Qt: covered by domain_tests with stand-in
// Pythons. Which packages, and the commands, are in PythonEnvPlan.hpp.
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

    // `computer`: PythonEnvManager's, for the tests.
    PythonEnvSwitch(std::filesystem::path venvBaseDir, std::filesystem::path requirementsFile,
                    std::optional<pyenv::State> computer = {});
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

    // Starts the install. false, and nothing started: one is running, or an
    // import has the environment (state() is then Refused).
    bool start();
    // Kills pip at once. The next setup (an import, or another click)
    // finishes the install.
    void cancel();

    State        state() const { return state_.load(); }
    bool         isRunning() const { return state_.load() == State::Running; }
    // pip's last line while it runs; afterwards what ended the run.
    std::string  lastLine() const;

    // What the environment's files said at the last refresh(): the sentinel,
    // against the computer's packages. refresh() reads them (no process is started); it
    // is also done when a change ends.
    pyenv::Situation situation() const;
    void             refresh();

private:
    void run(PythonEnvUse use);
    void setLine(const std::string& line);

    std::filesystem::path venvBaseDir_;
    std::filesystem::path requirementsFile_;

    std::optional<pyenv::State> computer_;

    std::atomic<State>       state_{State::Idle};

    ChangeGuard                 changeGuard_;
    mutable std::mutex          mutex_;
    std::string                 lastLine_;
    pyenv::Situation            situation_;

    // Last member: its thread is stopped and joined before the rest goes.
    jobs::Task task_{"python"};
};

// The row of the Settings page: what it says, and its one button.
namespace pyenv {

enum class RowAction {
    None,
    Install,   // installs, or brings to the app's versions
    Cancel,    // stops the install that is running
};

struct PackagesRow {
    std::string text;     // the state
    std::string note;     // a second line; may be empty
    std::string button;   // its label; empty: no button
    RowAction   action = RowAction::None;
    bool operator==(const PackagesRow&) const = default;
};

// A status line: no button while the packages are the app's. One is offered
// only when they are missing, not finished or of other versions, since
// nothing else than an import would install them, and an image needs them.
PackagesRow packagesRow(PythonEnvSwitch::State state, const std::string& lastLine, const Situation& files);

} // namespace pyenv
