#include "Logger.hpp"

#include <iostream>
#include <fstream>
#include <chrono>
#include <ctime>
#include <mutex>
#include <filesystem>
#include <functional>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <utility>

#if defined(_WIN32)
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  include <windows.h>
#  include <fcntl.h>
#  include <io.h>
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

// A second descriptor on the log file, for crashLine(): it must not touch the
// stream above nor its mutex. -1 until init() has opened the file.
static std::atomic<int>  s_crashFd{-1};
static std::atomic<bool> s_primary{true};

// The build's line (setBuildLine). Under s_logMutex.
static std::string s_buildLine;
// The tag of the lines this thread logs (Logger::ThreadTag); empty: none.
static thread_local std::string t_tag;

// "YYYY-MM-DD HH:MM:SS.mmm": the milliseconds put two lines of the same second
// in order of time across threads, and say how long a step took.
static std::string currentTimestamp() {
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000;
    char buf[32]; // "YYYY-MM-DD HH:MM:SS.mmm\0"
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    const std::size_t n = std::strftime(buf, sizeof(buf), "%Y-%m-%d %H:%M:%S", &tm);
    std::snprintf(buf + n, sizeof(buf) - n, ".%03d", static_cast<int>(ms));
    return buf;
}

// "[time][LEVEL] msg", with the thread's tag after the level when it has one.
static std::string lineOf(const char* level, const std::string& msg) {
    std::string line = "[" + currentTimestamp() + "][" + level + "]";
    if (!t_tag.empty()) line += "[" + t_tag + "]";
    return line + " " + msg;
}

void Logger::setBuildLine(const std::string& line) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    s_buildLine = line;
}

Logger::ThreadTag::ThreadTag(std::string tag) : before_(std::move(t_tag)) { t_tag = std::move(tag); }
Logger::ThreadTag::~ThreadTag() { t_tag = std::move(before_); }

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

// The path of initAtFirstLine() until the first line opens it. Under s_logMutex.
static std::string s_pendingPath;

static void openLog(const std::string& path);

void Logger::init(const std::string& path) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    s_pendingPath.clear();
    openLog(path);
}

void Logger::initAtFirstLine(const std::string& path) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    s_pendingPath = path;
}

// Called with s_logMutex held, before a line is written.
static void openPending() {
    if (s_pendingPath.empty()) return;
    const std::string path = std::move(s_pendingPath);
    s_pendingPath.clear();
    openLog(path);
}

// With s_logMutex held.
static void openLog(const std::string& path) {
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
    // Emptied, then opened to append: crashLine() writes through a descriptor
    // of its own, and a stream that kept its own position would write its next
    // line over the crash line.
    { const std::ofstream emptied(target, std::ios::out | std::ios::trunc); }
    s_logFile.open(target, std::ios::out | std::ios::app);
#if defined(_WIN32)
    // Log lines are UTF-8 (em dashes, arrows). Without a BOM, Notepad and
    // Windows PowerShell read the file as the ANSI code page and show mojibake.
    if (s_logFile.is_open()) s_logFile << "\xEF\xBB\xBF";
#endif
    writeLine("=== Image generation log — " + currentTimestamp() + " ===");
    if (!s_buildLine.empty()) writeLine(s_buildLine);
    if (!primary)
        writeLine("Another instance is already writing " + path + "; this instance logs to " + target);
    s_primary.store(primary);
    if (s_logFile.is_open()) {
#if defined(_WIN32)
        const int fd = ::_open(target.c_str(), _O_WRONLY | _O_APPEND | _O_BINARY);
#else
        const int fd = ::open(target.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
#endif
        const int before = s_crashFd.exchange(fd);
#if defined(_WIN32)
        if (before >= 0) ::_close(before);
#else
        if (before >= 0) ::close(before);
#endif
    }
}

bool Logger::isPrimaryInstance() {
    return s_primary.load();
}

// Only calls a signal handler may make: no lock, no stream, no allocation.
void Logger::crashLine(const char* text) noexcept {
    static const char prefix[] = "[CRASH] ";
    static const char newline[] = "\n";
    const auto put = [](int fd, const char* data, std::size_t size) {
#if defined(_WIN32)
        (void)::_write(fd, data, static_cast<unsigned int>(size));
#else
        const ssize_t ignored = ::write(fd, data, size);
        (void)ignored;
#endif
    };
    const std::size_t length = std::strlen(text);
    for (const int fd : {s_crashFd.load(), 2}) {
        if (fd < 0) continue;
        put(fd, prefix, sizeof(prefix) - 1);
        put(fd, text, length);
        put(fd, newline, 1);
    }
}

void Logger::info(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    openPending();
    const std::string line = lineOf("INFO", msg);
    std::cout << line << '\n' << std::flush;
    writeLine(line);
}

void Logger::warn(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    openPending();
    const std::string line = lineOf("WARN", msg);
    std::cout << line << '\n' << std::flush;
    writeLine(line);
}

void Logger::error(const std::string& msg) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    openPending();
    const std::string line = lineOf("ERROR", msg);
    std::cerr << line << '\n' << std::flush;
    writeLine(line);
}
