#include "Logger.hpp"

#include "../log/LogRetention.hpp"
#include "../platform/CrashTrace.hpp"
#include "../platform/ExclusiveLock.hpp"

#include <iostream>
#include <fstream>
#include <chrono>
#include <ctime>
#include <mutex>
#include <filesystem>
#include <optional>
#include <system_error>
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
#  include <fcntl.h>
#  include <unistd.h>
#endif

static std::ofstream s_logFile;
// The logger is called from the UI thread, the generation thread and the
// LLM / import / thumbnail workers; serialise the timestamp + stream writes.
static std::mutex    s_logMutex;

// A second descriptor on the log file, for crashLine(): it must not touch the
// stream above nor its mutex. -1 until a run has opened its file.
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

std::string Logger::buildLine() {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    return s_buildLine;
}

Logger::ThreadTag::ThreadTag(std::string tag) : before_(std::move(t_tag)) { t_tag = std::move(tag); }
Logger::ThreadTag::~ThreadTag() { t_tag = std::move(before_); }

static unsigned long currentPid() {
#if defined(_WIN32)
    return static_cast<unsigned long>(GetCurrentProcessId());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

// The run being written. Under s_logMutex.
static std::optional<Logger::Run>            s_pending;   // openAtFirstLine(), until the first line
static std::filesystem::path                 s_headPath;  // `<run>.log`; empty: no file
static std::filesystem::path                 s_tailPath;  // `<run>.tail.log`, once the head is full
static bool                                  s_inTail  = false;
static std::uintmax_t                        s_cap     = 0;   // bytes per file; 0: none
static std::uintmax_t                        s_written = 0;   // in the file being written
// The lock each run holds on its log's path: a run that starts later does not
// remove a file in use (logfiles::prune).
static std::optional<platform::ExclusiveLock> s_runLock;

static void rollOver();

static void writeLine(const std::string& line) {
    if (!s_logFile.is_open()) return;
    s_logFile << line << "\n";
    s_logFile.flush();
    s_written += line.size() + 1;
    if (s_cap > 0 && s_written >= s_cap) rollOver();
}

// The descriptor of crashLine() on `path`, the one before closed.
static void pointCrashLineAt(const std::filesystem::path& path) {
#if defined(_WIN32)
    const int fd = ::_wopen(path.wstring().c_str(), _O_WRONLY | _O_APPEND | _O_BINARY);
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_APPEND | O_CLOEXEC);
#endif
    const int before = s_crashFd.exchange(fd);
#if defined(_WIN32)
    if (before >= 0) ::_close(before);
#else
    if (before >= 0) ::close(before);
#endif
}

// The stream on `path`, emptied, then opened to append: crashLine() writes
// through a descriptor of its own, and a stream that kept its own position
// would write its next line over the crash line.
static void openStreamOn(const std::filesystem::path& path) {
    { const std::ofstream emptied(path, std::ios::out | std::ios::trunc); }
    if (s_logFile.is_open()) s_logFile.close();   // a stream still open would refuse to open
    s_logFile.clear();
    s_logFile.open(path, std::ios::out | std::ios::app);
    s_written = 0;
#if defined(_WIN32)
    // Log lines are UTF-8 (em dashes, arrows). Without a BOM, Notepad and
    // Windows PowerShell read the file as the ANSI code page and show mojibake.
    if (s_logFile.is_open()) s_logFile << "\xEF\xBB\xBF";
#endif
}

// The head is full: the run goes on in its tail, which starts again each time
// it is full. The head keeps the start of the run (the build, the settings,
// the load), the tail its last lines (what came before a crash).
static void rollOver() {
    constexpr std::uintmax_t kMb = 1024ull * 1024;
    const auto mb = std::to_string(s_cap / kMb);
    if (!s_inTail) {
        s_inTail   = true;
        s_tailPath = s_headPath.parent_path()
                   / (s_headPath.stem().string() + std::string(logfiles::kTailExt));
        openStreamOn(s_tailPath);
        pointCrashLineAt(s_tailPath);
        writeLine("=== Image generation log, its end — " + currentTimestamp() + " === " + s_headPath.filename().string()
                  + " reached " + mb + " MB and keeps the start of the run; this file keeps its last lines");
        return;
    }
    // Emptied in place: the stream and crashLine()'s descriptor append, and
    // go on at its new end.
    s_logFile.flush();
    std::error_code ec;
    std::filesystem::resize_file(s_tailPath, 0, ec);
    s_written = 0;
#if defined(_WIN32)
    if (!ec) s_logFile << "\xEF\xBB\xBF";
#endif
    writeLine("=== Image generation log, its end — " + currentTimestamp() + " === earlier lines dropped (this file reached "
              + mb + " MB); the start of the run is in " + s_headPath.filename().string());
}

// The log files of the versions before the `logs` folder, in the app's folder.
static int removeOldNames(const std::filesystem::path& dir) {
    int removed = 0;
    std::error_code ec;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        const std::string name = it->path().filename().string();
        const bool old = name == "Image_generator.log" || name == "Image_generator.log.lock"
                      || (name.starts_with("Image_generator.") && name.ends_with(".log")
                          && name.size() > 20
                          && name.find_first_not_of("0123456789", 16) == name.size() - 4);
        std::error_code removeError;
        if (old && std::filesystem::remove(it->path(), removeError)) ++removed;
    }
    return removed;
}

// With s_logMutex held.
static void openRun(const Logger::Run& run) {
    const std::filesystem::path dir = run.dir;
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    const std::time_t now = std::time(nullptr);
    std::tm local{};
#if defined(_WIN32)
    localtime_s(&local, &now);
#else
    localtime_r(&now, &local);
#endif
    const unsigned long pid = currentPid();
    const std::string name = logfiles::runName(local, run.kind, pid);
    s_headPath = dir / (name + std::string(logfiles::kLogExt));
    crashtrace::setDumpPath(dir / (name + std::string(logfiles::kDumpExt)));   // a crash's minidump, beside it
    s_tailPath.clear();
    s_inTail = false;
    s_cap    = run.cap;
    // Before the file is written: a run that prunes meanwhile sees it in use.
    s_runLock.reset();
    s_runLock.emplace(platform::ExclusiveLock::tryTake(s_headPath));
    openStreamOn(s_headPath);
    writeLine("=== Image generation log — " + currentTimestamp() + " === process " + std::to_string(pid));
    if (!s_buildLine.empty()) writeLine(s_buildLine);
    if (!s_primary.load()) writeLine("Another Image Generator of this folder is running beside this one");
    if (s_logFile.is_open()) pointCrashLineAt(s_headPath);

    if (!run.oldNamesDir.empty())
        if (const int old = removeOldNames(run.oldNamesDir); old > 0)
            writeLine("Removed " + std::to_string(old) + " log file(s) of the versions before the logs folder, from "
                      + run.oldNamesDir);
    if (const logfiles::Pruned pruned = logfiles::prune(dir, now); pruned.files > 0)
        writeLine("Removed " + std::to_string(pruned.files) + " file(s) of earlier runs from " + dir.string() + " ("
                  + std::to_string((pruned.bytes + 512ull * 1024) / (1024ull * 1024)) + " MB)");
}

void Logger::open(const Run& run) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    s_pending.reset();
    openRun(run);
}

void Logger::openAtFirstLine(Run run) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    s_pending = std::move(run);
}

void Logger::nameRun(std::string_view kind) {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    if (s_pending) s_pending->kind = std::string(kind);
}

std::string Logger::currentPath() {
    const std::lock_guard<std::mutex> lock(s_logMutex);
    return s_logFile.is_open() ? s_headPath.string() : std::string();
}

// Called with s_logMutex held, before a line is written.
static void openPending() {
    if (!s_pending) return;
    const Logger::Run run = std::move(*s_pending);
    s_pending.reset();
    openRun(run);
}

void Logger::setPrimaryInstance(bool primary) {
    s_primary.store(primary);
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
