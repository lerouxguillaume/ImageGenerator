#pragma once
// A lock that other processes of the app see: an import holds the model
// store's while it runs, the start's cleanup tries it before it touches what
// imports leave (model_store::importLock), and main() holds the instance claim
// for the whole process. The system lets it go when its holder ends, a crash
// included, so a stale lock never blocks a later start.
//
// Linux: `flock` on a file at the key's path (the file is created and stays).
// Windows: a named mutex, from the key's absolute path; nothing on disk (the
// app's folder may be a share). Both answer Held to a second take in the same
// process too: a cleanup beside an import of its own process stays out.
#include <filesystem>
#include <optional>

namespace platform {

class ExclusiveLock {
public:
    enum class State {
        Taken,    // held by this object
        Held,     // someone else holds it
        Failed,   // it could not be tried (a folder that cannot be made...)
    };

    // The lock named by `key` (the same path, the same lock), without waiting.
    static ExclusiveLock tryTake(const std::filesystem::path& key);

    ExclusiveLock(ExclusiveLock&& other) noexcept;
    ExclusiveLock& operator=(ExclusiveLock&& other) noexcept;
    ExclusiveLock(const ExclusiveLock&)            = delete;
    ExclusiveLock& operator=(const ExclusiveLock&) = delete;
    ~ExclusiveLock();

    // A lock moved from says Failed.
    State state() const { return state_; }
    bool  taken() const { return state_ == State::Taken; }

private:
    explicit ExclusiveLock(State state) : state_(state) {}
    void release() noexcept;

    State state_ = State::Failed;
#if defined(_WIN32)
    void* handle_ = nullptr;   // the mutex's HANDLE
#else
    int fd_ = -1;
#endif
};

} // namespace platform
