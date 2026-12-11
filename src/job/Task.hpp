#pragma once
// The thread of a long task that is not a Generate job: a LoRA training, an
// import, a change of the Python packages, the sheet of the epochs. What the
// four had each written again: the thread, the cancel flag, the process being
// run and killing it on cancel (also when the cancel came before the process
// existed), an exception out of the thread, the stop and join at the end.
// What each one says of itself (its phases, progress, texts) stays its own.
//
// Held as the LAST member of its owner: members are destroyed in reverse, so
// the task (its thread stopped and joined) goes before what the thread uses.
// A base class would be destroyed after them.
#include "../failure/Failure.hpp"
#include "../managers/Logger.hpp"

#include <atomic>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>

// Not included: Subprocess.hpp brings <windows.h> and its macros, and the
// owners' headers are included by the window's code. RunControl is complete
// where control() is called: the owners' .cpp files run processes.
class Subprocess;
struct RunControl;

namespace jobs {

class Task {
public:
    // `logTag`: what the log puts on the lines of the task's thread ("import",
    // "train"); empty: none.
    explicit Task(std::string logTag = {}) : logTag_(std::move(logTag)) {}
    Task(const Task&)            = delete;
    Task& operator=(const Task&) = delete;
    // Cancels the body that runs, and waits for it.
    ~Task();

    // Runs `body(std::stop_token)` on the task's thread. A body before it that
    // has not returned yet is waited for: whether one is still running is the
    // owner's to know (its own state, set before start). An exception out of
    // `body` goes to `onEscape(failure)` on the same thread (failure::of; the
    // owner says userText and logs what it logs), never to terminate.
    // `body` may be move-only.
    template <class Body, class OnEscape>
    void start(Body body, OnEscape onEscape) {
        wait();
        cancel_.store(false);
        {
            std::lock_guard lock(processMutex_);
            process_.reset();
        }
        thread_ = std::jthread([body = std::move(body), onEscape = std::move(onEscape),
                                tag = logTag_](std::stop_token stop) mutable {
            const std::optional<Logger::ThreadTag> named = tag.empty() ? std::nullopt
                                                                        : std::optional<Logger::ThreadTag>(std::in_place, tag);
            try {
                body(std::move(stop));
            } catch (const std::exception& e) {
                onEscape(failure::of(e));
            } catch (...) {
                onEscape(failure::unknown("unknown error"));
            }
        });
    }

    // Any thread: the flag, the stop token, and the process being run killed.
    void cancel();
    bool cancelRequested() const { return cancel_.load(); }
    // For what waits with a flag (PythonEnvUse::acquire).
    const std::atomic<bool>& cancelFlag() const { return cancel_; }
    // For runToCompletion: the cancel flag, and the hook that keeps the
    // process so that cancel() can kill it at once, not at its next line.
    RunControl control();
    // Waits for the body to return (nothing when none was started).
    void wait();

private:
    std::string                 logTag_;
    std::atomic<bool>           cancel_{false};
    std::mutex                  processMutex_;
    std::shared_ptr<Subprocess> process_;
    // Last member: stopped and joined before the rest goes.
    std::jthread                thread_;
};

} // namespace jobs
