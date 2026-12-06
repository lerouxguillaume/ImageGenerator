#pragma once
// An OS dialog (file or folder chooser) run off the UI thread: the window
// keeps drawing while it is open, and its answer is taken when it is there.
// Header-only and free of SFML / app state, so domain_tests covers it.
//
// The thread is detached and owns its state: closing the app with a dialog
// open does not wait for the dialog (a std::async future would, in its
// destructor). The function given must not touch anything that can be gone by
// then: it gets its arguments by value and returns its answer.
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

template <class Result>
class DialogTask {
public:
    // A dialog was started and its answer has not been taken yet.
    bool open() const { return state_ != nullptr; }

    // Starts `ask` on its own thread. false, and nothing started, while a
    // dialog is already open: one at a time, the click is dropped.
    template <class Ask>
    bool start(Ask ask) {
        if (state_) return false;
        auto state = std::make_shared<State>();
        state_ = state;
        std::thread([state, ask = std::move(ask)]() mutable {
            Result answer{};
            try { answer = ask(); } catch (...) {}   // NOLINT(bugprone-empty-catch): a dialog that fails is a dialog closed
            std::lock_guard lock(state->mutex);
            state->answer = std::move(answer);
        }).detach();
        return true;
    }

    // The answer, once: empty while the dialog is still open or none was
    // started. Never blocks.
    std::optional<Result> poll() {
        if (!state_) return std::nullopt;
        std::optional<Result> answer;
        {
            std::lock_guard lock(state_->mutex);
            if (!state_->answer) return std::nullopt;
            answer = std::move(state_->answer);
        }
        state_.reset();
        return answer;
    }

private:
    struct State {
        std::mutex            mutex;
        std::optional<Result> answer;
    };
    std::shared_ptr<State> state_;
};
