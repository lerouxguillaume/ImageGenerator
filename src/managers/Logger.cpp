#include "Logger.hpp"

#include <iostream>
#include <fstream>
#include <chrono>
#include <ctime>
#include <mutex>
#include <filesystem>
#include <functional>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#else
#  include <cerrno>
#  include <fcntl.h>
#  include <sys/file.h>
#  include <unistd.h>
#endif

static std::ofstream s_logFile;
// The logger is called from the UI thread, the generation thread and the
// LLM / import / thumbnail workers; serialise the timestamp + stream writes.
static std::mutex    s_logMutex;

static std::string currentTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    char buf[20]; // "YYYY-MM-DD HH:MM:SS\0"
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    return buf;
}

static void writeLine(const std::string& line) {
    if (s_logFile.is_open()) {
        s_logFile << line << "\n";
        s_logFile.flush();
    }
}

// True when this process is the first live one to claim the log at `path`.
// The claim is held until the process exits (the OS releases it, also on a
// crash), so a stale lock can never block a later launch. If the claim cannot
// be attempted at all, behave like the only instance.
static bool claimLogFile(const std::string& path) {
    std::error_code ec;
    std::filesystem::path abs = std::filesystem::absolute(path, ec);
    if (ec) abs = path;
#if defined(_WIN32)
    // Named mutex rather than a lock file: nothing to create on the (possibly
    // shared / read-only) app folder. Deliberately leaked.
    const std::string name = "Local\\ImageGenerator.log."
                           + std::to_string(std::hash<std::string>{}(abs.string()));
    const HANDLE h = CreateMutexA(nullptr, FALSE, name.c_str());
    if (!h) return true;
    return GetLastError() != ERROR_ALREADY_EXISTS;
#else
    const int fd = ::open((abs.string() + ".lock").c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (fd < 0) return true;
    if (::flock(fd, LOCK_EX | LOCK_NB) == 0) return true;   // fd deliberately leaked
    const bool held = (errno == EWOULDBLOCK);
    ::close(fd);
    return !held;
#endif
}

static unsigned long currentPid() {
#if defined(_WIN32)
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

void Logger::init(const std::string& path) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    // A second instance must not truncate the log the first one is writing:
    // it logs to "<stem>.<pid><ext>" next to it instead.
    std::string target = path;
    const bool primary = claimLogFile(path);
    if (!primary) {
        std::filesystem::path p(path);
        const std::string ext = p.extension().string();
        p.replace_extension();
        target = p.string() + "." + std::to_string(currentPid()) + ext;
    }
    s_logFile.open(target, std::ios::out | std::ios::trunc);
#if defined(_WIN32)
    // Log lines are UTF-8 (em dashes, arrows). Without a BOM, Notepad and
    // Windows PowerShell read the file as the ANSI code page and show mojibake.
    if (s_logFile.is_open()) s_logFile << "\xEF\xBB\xBF";
#endif
    writeLine("=== Image generation log — " + currentTimestamp() + " ===");
    if (!primary)
        writeLine("Another instance is already writing " + path + "; this instance logs to " + target);
}

void Logger::info(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    const std::string line = "[" + currentTimestamp() + "][INFO] " + msg;
    std::cout << line << '\n' << std::flush;
    writeLine(line);
}

void Logger::warn(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    const std::string line = "[" + currentTimestamp() + "][WARN] " + msg;
    std::cout << line << '\n' << std::flush;
    writeLine(line);
}

void Logger::error(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    const std::string line = "[" + currentTimestamp() + "][ERROR] " + msg;
    std::cerr << line << '\n' << std::flush;
    writeLine(line);
}
