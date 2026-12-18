#pragma once
#include <atomic>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

// Cross-platform subprocess with stdout/stderr capture and kill support.
// Intended to be used from a single background thread: start(), then loop
// readLine() until it returns false, then wait() for the exit code. kill() is
// the exception: it may be called from any thread (the UI cancelling a run).
//
// The child runs in its own process group (POSIX) / Job Object (Windows), and
// kill() takes down the WHOLE TREE. Killing only the direct child left its own
// children running (pip's workers, verify_model.py under import_model.py), and
// those kept the output pipe open, so readLine() went on blocking after a cancel.
//
// Every child is started with PYTHONUTF8=1 in its environment, which its own
// children inherit (pip, verify_model.py). On Windows a Python writes to a pipe
// in the system code page (cp1252 on a French Windows) and this app reads the
// lines as UTF-8: a status or ERROR: line that names a file with an accent
// came back garbled. The variable makes every Python write, and read what
// another Python wrote, in UTF-8, and open() without an encoding too. It is
// set here and not by each caller so that no Python the app starts is left out.
class Subprocess {
public:
    Subprocess() = default;
    ~Subprocess();

    Subprocess(const Subprocess&)            = delete;
    Subprocess& operator=(const Subprocess&) = delete;

    // Launch process. args[0] is the executable. Returns false on failure.
    bool start(const std::vector<std::string>& args,
               const std::filesystem::path& workDir = {});

    // Block until a '\n'-terminated line is available.
    // Returns false on EOF or read error (process finished).
    bool readLine(std::string& line);

    // ── A child the app talks with (the engine) ──────────────────────────────
    // Launched like start(), with two more pipes:
    //  - its stdin is an input the app writes lines to (writeLine) and closes
    //    (closeInput), which is how such a child is told to end;
    //  - a pipe of its own for what it says to the app (readMessageLine),
    //    apart from its output, which stays what readLine() gives: a line a
    //    library prints can then never be taken for a message.
    // The child is told which pipe is its own on its command line: every
    // argument equal to kChannelArg is replaced by the pipe's number, a
    // descriptor (POSIX) or a handle (Windows, kChannelIsHandle).
    // Of this process's descriptors and handles the child inherits these three
    // pipes' ends and nothing else that this class opened: another child
    // started meanwhile does not keep the input open after closeInput().
    // (Windows: nothing else at all. POSIX: what the rest of the app left
    // without close-on-exec, as for start().)
    static constexpr std::string_view kChannelArg = "{channel}";
#ifdef _WIN32
    static constexpr bool kChannelIsHandle = true;
#else
    static constexpr bool kChannelIsHandle = false;
#endif
    bool startTalking(const std::vector<std::string>& args,
                      const std::filesystem::path& workDir = {});

    // One line to the child's input (the end of line is added). False when it
    // cannot be written: the child is gone, or was not started by
    // startTalking(). Never a signal: a child that died is an answer, not the
    // end of the app. writeLine() and closeInput() are for one thread at a
    // time between them; the caller holds a lock if it has several.
    bool writeLine(std::string_view line);
    // The child reads the end of its input. Safe to call again.
    void closeInput();
    // readLine() for the child's own pipe. May be called from another thread
    // than the one that calls readLine().
    bool readMessageLine(std::string& line);

    // wait() that gives up: the exit code if the process ends within `time`,
    // nothing otherwise (it is then still to be waited for, or ended). Same
    // thread as wait().
    std::optional<int> waitFor(std::chrono::milliseconds time);

    // Terminate the process and every process it started (SIGTERM to the group /
    // TerminateJobObject). Safe to call if not running, and from another thread.
    void kill();

    // Block until the process exits. Returns the exit code (-1 on error).
    int wait();

    // End of a cancelled run: kill() and do not return before the process has
    // ended. POSIX: SIGTERM to the tree, SIGKILL after about half a second for
    // a process that ignores it, and the child is reaped (no zombie). Windows:
    // the job is terminated, which cannot be refused, and the process waited
    // for. A plain wait() after kill() would block for ever on a child that
    // ignores SIGTERM. Safe to call if not running. Same thread as wait().
    void terminateAndReap();

    bool isStarted()  const noexcept { return started_; }
    // On Windows: GetLastError() value from a failed start(). 0 on Linux or success.
    int  lastError()  const noexcept { return lastError_; }

private:
#ifdef _WIN32
    // Atomic: kill() reads them from another thread while start() / wait() run.
    std::atomic<HANDLE> hProcess_{INVALID_HANDLE_VALUE};
    std::atomic<HANDLE> hJob_{nullptr};   // null: no job (fallback = single process)
    HANDLE hStdoutRead_  = INVALID_HANDLE_VALUE;
    HANDLE hMessageRead_ = INVALID_HANDLE_VALUE;   // startTalking(): the child's own pipe
    HANDLE hInputWrite_  = INVALID_HANDLE_VALUE;   // and its stdin
#else
    std::atomic<int> pid_{-1};            // also the process-group id
    int stdoutFd_  = -1;
    int messageFd_ = -1;                  // startTalking(): the child's own pipe
    int inputFd_   = -1;                  // and its stdin (a socket: see writeLine)
#endif
    // The two things read from the child, each with what was read of it and
    // not yet given as a line.
    struct Stream {
        bool        messages = false;    // the child's own pipe, not its output
        std::string held;                // read, not yet given as a line
        std::size_t scanned = 0;         // the part of `held` known to hold no newline
    };
    Stream output_{.messages = false, .held = {}, .scanned = 0};
    Stream messages_{.messages = true, .held = {}, .scanned = 0};

    bool launch(const std::vector<std::string>& args, const std::filesystem::path& workDir, bool talking);
    // Up to `size` bytes of a stream, as soon as some are there. 0 or less:
    // its end, or a read error.
    long readSome(const Stream& from, char* buffer, std::size_t size);
    bool readLineOf(Stream& from, std::string& line);

    bool started_   = false;
    int  lastError_ = 0;
};

// ── Windows command line ──────────────────────────────────────────────────────
// CreateProcess takes one string, split again by the child's C runtime. These
// build it by that runtime's rules. Compiled on every platform so the domain
// tests cover them; only the Windows Subprocess uses them.

// One argument, quoted. A '"' is escaped with a backslash, and the backslashes
// right before a '"' or before the end of the argument are doubled: left
// single, `C:\models\` became `"C:\models\"`, whose last `\"` reads as an
// escaped quote, so the argument swallowed the one after it.
std::string windowsQuoteArg(const std::string& arg);
// All arguments quoted and joined with spaces.
std::string windowsCommandLine(const std::vector<std::string>& args);

// ── Cancellable run ───────────────────────────────────────────────────────────
// Run a command to completion, forwarding its output, with a way out.

inline constexpr int kRunLaunchFailed = -1;
inline constexpr int kRunCancelled    = -2;

struct RunControl {
    // Set by the owner (any thread) to abandon the run.
    const std::atomic<bool>* cancel = nullptr;
    // Called with the process before it starts and with nullptr once it has
    // ended, so the owner can kill() it the moment cancel is requested — a
    // command that prints nothing (pip downloading) never reaches the per-line
    // check. The owner must kill() in this hook if cancel is already set.
    std::function<void(const std::shared_ptr<Subprocess>&)> onProcess;

    bool cancelled() const { return cancel && cancel->load(); }
};

// What the caller cannot read from the returned code alone.
struct RunReport {
    bool started     = false;   // start() succeeded: a process ran
    int  launchError = 0;       // Subprocess::lastError() when it did not
};

// Returns the exit code, kRunLaunchFailed, or kRunCancelled (nothing was
// started, or the run was killed because cancel was set). The process is
// always waited for before this returns, cancelled or not: nothing of it is
// still running or writing afterwards. `workDir` as for Subprocess::start().
// A process can itself exit with -1: `report->started` tells that from a
// launch that failed.
int runToCompletion(const std::vector<std::string>& args,
                    const std::function<void(const std::string&)>& onLine,
                    const RunControl& control = {},
                    const std::filesystem::path& workDir = {},
                    RunReport* report = nullptr);
