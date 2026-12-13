#include "ExclusiveLock.hpp"

#include <string>
#include <system_error>
#include <utility>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <functional>
#else
#  include <cerrno>
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#endif

namespace platform {

ExclusiveLock ExclusiveLock::tryTake(const std::filesystem::path& key) {
    std::error_code ec;
    std::filesystem::path abs = std::filesystem::absolute(key, ec);
    if (ec) abs = key;
#if defined(_WIN32)
    // The mutex is not owned: its existence is the lock. It lives while a
    // handle is open, and the system closes them when the process ends.
    const std::wstring name = L"Local\\ImageGenerator."
                            + std::to_wstring(std::hash<std::wstring>{}(abs.lexically_normal().wstring()));
    const HANDLE h = CreateMutexW(nullptr, FALSE, name.c_str());
    if (!h) return ExclusiveLock(State::Failed);
    if (GetLastError() == ERROR_ALREADY_EXISTS) {
        CloseHandle(h);
        return ExclusiveLock(State::Held);
    }
    ExclusiveLock lock(State::Taken);
    lock.handle_ = h;
    return lock;
#else
    std::filesystem::create_directories(abs.parent_path(), ec);
    const int fd = ::open(abs.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) return ExclusiveLock(State::Failed);
    if (::flock(fd, LOCK_EX | LOCK_NB) != 0) {
        const bool held = errno == EWOULDBLOCK;
        ::close(fd);
        return ExclusiveLock(held ? State::Held : State::Failed);
    }
    ExclusiveLock lock(State::Taken);
    lock.fd_ = fd;
    return lock;
#endif
}

ExclusiveLock::ExclusiveLock(ExclusiveLock&& other) noexcept : state_(other.state_) {
#if defined(_WIN32)
    handle_ = std::exchange(other.handle_, nullptr);
#else
    fd_ = std::exchange(other.fd_, -1);
#endif
    other.state_ = State::Failed;
}

ExclusiveLock& ExclusiveLock::operator=(ExclusiveLock&& other) noexcept {
    if (this != &other) {
        release();
        state_ = std::exchange(other.state_, State::Failed);
#if defined(_WIN32)
        handle_ = std::exchange(other.handle_, nullptr);
#else
        fd_ = std::exchange(other.fd_, -1);
#endif
    }
    return *this;
}

ExclusiveLock::~ExclusiveLock() { release(); }

void ExclusiveLock::release() noexcept {
#if defined(_WIN32)
    if (handle_) CloseHandle(static_cast<HANDLE>(handle_));
    handle_ = nullptr;
#else
    if (fd_ >= 0) ::close(fd_);   // the flock goes with the last descriptor
    fd_ = -1;
#endif
    if (state_ == State::Taken) state_ = State::Failed;
}

} // namespace platform
