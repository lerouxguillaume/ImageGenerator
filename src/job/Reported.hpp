#pragma once
// A value a running job reports (its step, its stage): an atomic that also
// tells one listener that it changed. The pipeline writes it as it wrote the
// plain atomic (store, fetch_add); the Qt window, which must not read a
// worker's values at each frame, is told through the listener and reads then.
// A command sets no listener and nothing more happens than the store.
#include <atomic>
#include <functional>

namespace jobs {

// What is called after a change, on the thread that made it (the worker):
// it must only hand over to the listener's own thread. Null: nobody listens.
using ChangeListener = std::function<void()>;

template <class T>
class Reported {
public:
    Reported() = default;
    explicit Reported(T value) : value_(value) {}
    Reported(const Reported&)            = delete;
    Reported& operator=(const Reported&) = delete;

    T    load() const { return value_.load(); }
    void store(T value) {
        value_.store(value);
        tell();
    }
    T fetch_add(T n) {
        const T before = value_.fetch_add(n);
        tell();
        return before;
    }

    // The listener lives in the owner of the value (JobStatus) and is set
    // while no job runs: it is read here without a lock.
    void listenThrough(const ChangeListener* listener) { listener_ = listener; }

private:
    void tell() const {
        if (listener_ && *listener_) (*listener_)();
    }

    std::atomic<T>        value_{};
    const ChangeListener* listener_ = nullptr;
};

} // namespace jobs
