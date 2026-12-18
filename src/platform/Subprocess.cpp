#include "Subprocess.hpp"

#include <algorithm>
#include <cstddef>
#include <string>

// ── Windows command line (platform-neutral, see the header) ──────────────────

std::string windowsQuoteArg(const std::string& arg) {
    std::string out = "\"";
    size_t backslashes = 0;   // length of the run of '\\' just before the current char
    for (const char c : arg) {
        if (c == '\\') {
            ++backslashes;
            continue;
        }
        if (c == '"') {
            // Each backslash of the run is doubled, plus one to escape the quote.
            out.append(backslashes * 2 + 1, '\\');
        } else {
            // Backslashes not followed by a quote are literal.
            out.append(backslashes, '\\');
        }
        out += c;
        backslashes = 0;
    }
    // A trailing run sits right before the closing quote: doubled.
    out.append(backslashes * 2, '\\');
    out += '"';
    return out;
}

std::string windowsCommandLine(const std::vector<std::string>& args) {
    std::string cmd;
    for (const auto& arg : args) {
        if (!cmd.empty()) cmd += ' ';
        cmd += windowsQuoteArg(arg);
    }
    return cmd;
}

// The variable every child is given (see the header).
static constexpr const char* kUtf8Variable = "PYTHONUTF8";

// `args` with the child's own pipe named where it is asked for.
static std::vector<std::string> withChannel(std::vector<std::string> args, const std::string& channel) {
    for (std::string& arg : args)
        if (arg == Subprocess::kChannelArg) arg = channel;
    return args;
}

bool Subprocess::start(const std::vector<std::string>& args, const std::filesystem::path& workDir) {
    return launch(args, workDir, false);
}

bool Subprocess::startTalking(const std::vector<std::string>& args, const std::filesystem::path& workDir) {
    return launch(args, workDir, true);
}

#ifdef _WIN32
// ═══════════════════════════════════════════════════════════════════════════
// Windows implementation
// ═══════════════════════════════════════════════════════════════════════════
#include <cstdint>
#include <mutex>
#include <sstream>

// Set once in this process's own environment, which CreateProcess hands to the
// child: the app itself is no Python and reads the variable nowhere.
static void giveChildrenUtf8() {
    static std::once_flag once;
    std::call_once(once, [] { SetEnvironmentVariableA(kUtf8Variable, "1"); });
}

Subprocess::~Subprocess() {
    kill();
    closeInput();
    if (hStdoutRead_ != INVALID_HANDLE_VALUE) CloseHandle(hStdoutRead_);
    if (hMessageRead_ != INVALID_HANDLE_VALUE) CloseHandle(hMessageRead_);
    const HANDLE process = hProcess_.exchange(INVALID_HANDLE_VALUE);
    if (process != INVALID_HANDLE_VALUE) CloseHandle(process);
    // Closing the last handle to the job also ends whatever is left in it
    // (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE).
    if (const HANDLE job = hJob_.exchange(nullptr)) CloseHandle(job);
}

// A job that kills its processes when it is terminated or its handle is closed
// (including when this app crashes). nullptr if it cannot be set up.
static HANDLE createKillOnCloseJob() {
    HANDLE job = CreateJobObjectA(nullptr, nullptr);
    if (!job) return nullptr;
    JOBOBJECT_EXTENDED_LIMIT_INFORMATION info{};
    info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    if (!SetInformationJobObject(job, JobObjectExtendedLimitInformation, &info, sizeof(info))) {
        CloseHandle(job);
        return nullptr;
    }
    return job;
}

// A pipe whose `inherited` end goes to the child and whose other end stays
// here. False when it cannot be made.
static bool makePipe(HANDLE& read, HANDLE& write, bool childReads) {
    SECURITY_ATTRIBUTES sa{};
    sa.nLength        = sizeof(sa);
    sa.bInheritHandle = TRUE;
    if (!CreatePipe(&read, &write, &sa, 0)) return false;
    SetHandleInformation(childReads ? write : read, HANDLE_FLAG_INHERIT, 0);
    return true;
}

static void closeHandle(HANDLE& handle) {
    if (handle != INVALID_HANDLE_VALUE) CloseHandle(handle);
    handle = INVALID_HANDLE_VALUE;
}

bool Subprocess::launch(const std::vector<std::string>& args,
                        const std::filesystem::path& workDir, bool talking) {
    if (args.empty()) return false;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength              = sizeof(sa);
    sa.bInheritHandle       = TRUE;

    HANDLE hWrite = INVALID_HANDLE_VALUE;
    if (!makePipe(hStdoutRead_, hWrite, false)) return false;

    // The child's input. Talking: a pipe this process writes to. Otherwise NUL,
    // so child processes (including Python's own internal subprocesses, e.g.
    // venv spawning pip) get a valid, inheritable stdin handle. Passing
    // INVALID_HANDLE_VALUE causes WinError 6 when Python 3.12+ tries to
    // duplicate the handle into its own child processes.
    HANDLE hChildIn     = INVALID_HANDLE_VALUE;
    HANDLE hMessageWrite = INVALID_HANDLE_VALUE;
    if (talking) {
        if (!makePipe(hChildIn, hInputWrite_, true) || !makePipe(hMessageRead_, hMessageWrite, false)) {
            lastError_ = static_cast<int>(GetLastError());
            closeHandle(hWrite);
            closeHandle(hStdoutRead_);
            closeHandle(hChildIn);
            closeHandle(hInputWrite_);
            closeHandle(hMessageRead_);
            return false;
        }
    } else {
        hChildIn = CreateFileA("nul", GENERIC_READ,
            FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    }

    STARTUPINFOEXA six{};
    STARTUPINFOA&  si = six.StartupInfo;
    si.cb         = talking ? sizeof(six) : sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = hWrite;
    si.hStdError  = hWrite;
    si.hStdInput  = (hChildIn != INVALID_HANDLE_VALUE) ? hChildIn : nullptr;

    // Talking: the child inherits its three pipe ends and no other handle of
    // this process. It lives as long as the window, and a handle it held by
    // accident (another child's pipe, a file being replaced) would stay open
    // as long.
    std::vector<char> attributeStorage;
    LPPROC_THREAD_ATTRIBUTE_LIST attributes = nullptr;
    HANDLE inherited[3] = {hChildIn, hWrite, hMessageWrite};
    if (talking) {
        SIZE_T size = 0;
        InitializeProcThreadAttributeList(nullptr, 1, 0, &size);
        attributeStorage.resize(size);
        attributes = reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributeStorage.data());
        if (!InitializeProcThreadAttributeList(attributes, 1, 0, &size)
            || !UpdateProcThreadAttribute(attributes, 0, PROC_THREAD_ATTRIBUTE_HANDLE_LIST, inherited,
                                          sizeof(inherited), nullptr, nullptr)) {
            lastError_ = static_cast<int>(GetLastError());
            closeHandle(hWrite);
            closeHandle(hStdoutRead_);
            closeHandle(hChildIn);
            closeHandle(hInputWrite_);
            closeHandle(hMessageRead_);
            closeHandle(hMessageWrite);
            return false;
        }
        six.lpAttributeList = attributes;
    }

    std::string cmd = windowsCommandLine(
        talking ? withChannel(args, std::to_string(reinterpret_cast<std::uintptr_t>(hMessageWrite))) : args);
    giveChildrenUtf8();

    // Keep wdStr alive for the duration of CreateProcessA — workDir.string()
    // returns a temporary which would be destroyed before the call otherwise.
    const std::string wdStr = workDir.empty() ? std::string{} : workDir.string();
    const char* wd = wdStr.empty() ? nullptr : wdStr.c_str();

    // Start suspended so the process is inside the job before it can spawn
    // children of its own (they inherit the job). Without a job: plain start.
    HANDLE job = createKillOnCloseJob();

    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessA(
        nullptr, cmd.data(), nullptr, nullptr,
        TRUE, CREATE_NO_WINDOW | (job ? CREATE_SUSPENDED : 0) | (talking ? EXTENDED_STARTUPINFO_PRESENT : 0),
        nullptr, wd, &si, &pi);
    const DWORD startError = ok ? 0 : GetLastError();

    if (attributes) DeleteProcThreadAttributeList(attributes);
    closeHandle(hWrite);
    closeHandle(hChildIn);
    closeHandle(hMessageWrite);

    if (!ok) {
        lastError_ = static_cast<int>(startError);
        closeHandle(hStdoutRead_);
        closeHandle(hInputWrite_);
        closeHandle(hMessageRead_);
        if (job) CloseHandle(job);
        return false;
    }

    if (job) {
        // Can fail when this app itself runs in a job that forbids nesting:
        // fall back to killing the single process.
        if (!AssignProcessToJobObject(job, pi.hProcess)) {
            CloseHandle(job);
            job = nullptr;
        }
        ResumeThread(pi.hThread);
    }
    hJob_     = job;
    hProcess_ = pi.hProcess;
    CloseHandle(pi.hThread);
    started_ = true;
    return true;
}

bool Subprocess::writeLine(std::string_view line) {
    if (hInputWrite_ == INVALID_HANDLE_VALUE) return false;
    std::string data(line);
    data += '\n';
    std::size_t sent = 0;
    while (sent < data.size()) {
        DWORD written = 0;
        if (!WriteFile(hInputWrite_, data.data() + sent, static_cast<DWORD>(data.size() - sent), &written, nullptr)
            || written == 0)
            return false;
        sent += written;
    }
    return true;
}

void Subprocess::closeInput() { closeHandle(hInputWrite_); }

std::optional<int> Subprocess::waitFor(std::chrono::milliseconds time) {
    const HANDLE process = hProcess_.load();
    if (process == INVALID_HANDLE_VALUE) return -1;
    if (WaitForSingleObject(process, static_cast<DWORD>(std::max<long long>(time.count(), 0))) != WAIT_OBJECT_0)
        return std::nullopt;
    DWORD code = static_cast<DWORD>(-1);
    GetExitCodeProcess(process, &code);
    return static_cast<int>(code);
}

long Subprocess::readSome(const Stream& from, char* buffer, std::size_t size) {
    const HANDLE handle = from.messages ? hMessageRead_ : hStdoutRead_;
    if (handle == INVALID_HANDLE_VALUE) return 0;
    DWORD bytesRead = 0;
    if (!ReadFile(handle, buffer, static_cast<DWORD>(size), &bytesRead, nullptr)) return 0;
    return static_cast<long>(bytesRead);
}

void Subprocess::kill() {
    if (const HANDLE job = hJob_.load()) {
        TerminateJobObject(job, 1);          // the process and all its descendants
        return;
    }
    const HANDLE process = hProcess_.load();
    if (process != INVALID_HANDLE_VALUE)
        TerminateProcess(process, 1);
}

void Subprocess::terminateAndReap() {
    kill();
    const HANDLE process = hProcess_.load();
    if (process != INVALID_HANDLE_VALUE) WaitForSingleObject(process, INFINITE);
}

int Subprocess::wait() {
    const HANDLE process = hProcess_.load();
    if (process == INVALID_HANDLE_VALUE) return -1;
    WaitForSingleObject(process, INFINITE);
    DWORD code = static_cast<DWORD>(-1);
    GetExitCodeProcess(process, &code);
    return static_cast<int>(code);
}

#else
// ═══════════════════════════════════════════════════════════════════════════
// POSIX implementation
// ═══════════════════════════════════════════════════════════════════════════
#include <cerrno>
#include <csignal>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>

extern char** environ;   // NOLINT(readability-redundant-declaration): POSIX asks the program to declare it

// Signal the child's whole process group (the child is its leader, see start());
// fall back to the single process if the group does not exist yet.
static void signalTree(int pid, int sig) {
    if (::kill(-pid, sig) != 0) ::kill(pid, sig);
}

Subprocess::~Subprocess() {
    closeInput();
    if (stdoutFd_ >= 0) ::close(stdoutFd_);
    if (messageFd_ >= 0) ::close(messageFd_);
    terminateAndReap();
}

void Subprocess::terminateAndReap() {
    const int pid = pid_.load();
    if (pid <= 0) return;   // already reaped by wait()

    // Still running (cancel / early exit): terminate the tree and REAP the
    // child, so no zombie is left behind. Escalate to SIGKILL if SIGTERM is
    // ignored; the group gets it either way, for any descendant still alive.
    signalTree(pid, SIGTERM);
    bool reaped = false;
    for (int i = 0; i < 50 && !reaped; ++i) {            // up to ~500 ms
        reaped = ::waitpid(pid, nullptr, WNOHANG) != 0;
        if (!reaped) ::usleep(10'000);
    }
    // Group only from here on: once the child is reaped its pid may be reused,
    // and a single-process fallback could hit an unrelated process.
    ::kill(-pid, SIGKILL);
    if (!reaped) { ::kill(pid, SIGKILL); ::waitpid(pid, nullptr, 0); }
    pid_ = -1;
}

static void closeBoth(int fds[2]) {
    for (int k = 0; k < 2; ++k)
        if (fds[k] >= 0) ::close(fds[k]);
}

bool Subprocess::launch(const std::vector<std::string>& args,
                        const std::filesystem::path& workDir, bool talking) {
    if (args.empty()) return false;

    int pipefd[2];
    if (::pipe(pipefd) != 0) return false;

    // Talking: the child's input and its own pipe. Every end is made
    // close-on-exec, so that no other child of the app holds one (an import
    // started while the engine runs would keep the engine's input open after
    // closeInput()); the child's ends are given to it below, by hand.
    // The input is a socket and not a pipe: a write to a pipe whose reader has
    // died raises SIGPIPE, which ends the app; a socket takes MSG_NOSIGNAL.
    int input[2]   = {-1, -1};   // [0] here, [1] the child's stdin
    int message[2] = {-1, -1};   // [0] here, [1] the child's
    if (talking) {
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, input) != 0
            || ::pipe2(message, O_CLOEXEC) != 0) {
            closeBoth(pipefd);
            closeBoth(input);
            closeBoth(message);
            return false;
        }
        // Never 0, 1 or 2 (an app started with those closed): the child's
        // redirections below would write over it.
        if (message[1] < 3) {
            const int moved = ::fcntl(message[1], F_DUPFD_CLOEXEC, 3);
            ::close(message[1]);
            message[1] = moved;
            if (moved < 0) {
                closeBoth(pipefd);
                closeBoth(input);
                closeBoth(message);
                return false;
            }
        }
    }

    // Built before the fork: the process has other threads, and between fork
    // and exec only async-signal-safe calls are allowed, which rules out the
    // allocations of a copy made in the child.
    std::vector<std::string> argStorage = talking ? withChannel(args, std::to_string(message[1])) : args;
    std::vector<char*> argv;
    argv.reserve(argStorage.size() + 1);
    for (auto& a : argStorage) argv.push_back(a.data());
    argv.push_back(nullptr);
    const std::string workDirStr = workDir.string();
    // The child's environment: this process's, with the UTF-8 variable. A copy
    // given to exec, not a setenv() here: other threads read the environment.
    const std::string utf8Prefix = std::string(kUtf8Variable) + "=";
    std::vector<std::string> envStorage;
    for (char** e = environ; e && *e; ++e)
        if (std::strncmp(*e, utf8Prefix.c_str(), utf8Prefix.size()) != 0) envStorage.emplace_back(*e);
    envStorage.push_back(utf8Prefix + "1");
    std::vector<char*> envp;
    envp.reserve(envStorage.size() + 1);
    for (auto& e : envStorage) envp.push_back(e.data());
    envp.push_back(nullptr);

    pid_t child = ::fork();
    if (child < 0) {
        closeBoth(pipefd);
        closeBoth(input);
        closeBoth(message);
        return false;
    }

    if (child == 0) {
        // Child: redirect stdout + stderr to write end of pipe
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);
        if (talking) {
            // Its input (a dup2 result is not close-on-exec), and its own
            // pipe kept open across the exec under the number it was told.
            ::dup2(input[1], STDIN_FILENO);
            ::fcntl(message[1], F_SETFD, 0);
        }

        // Own process group, so kill() can take down everything this command
        // starts. (Also done by the parent below: whichever runs first wins.)
        ::setpgid(0, 0);

        if (!workDirStr.empty() && ::chdir(workDirStr.c_str()) != 0)
            ::_exit(127);

        ::execvpe(argv[0], argv.data(), envp.data());
        ::_exit(127);
    }

    // Parent
    ::close(pipefd[1]);
    if (talking) {
        ::close(input[1]);
        ::close(message[1]);
        inputFd_   = input[0];
        messageFd_ = message[0];
    }
    ::setpgid(child, child);   // fails harmlessly once the child has exec'ed
    pid_      = child;
    stdoutFd_ = pipefd[0];
    started_  = true;
    return true;
}

bool Subprocess::writeLine(std::string_view line) {
    if (inputFd_ < 0) return false;
    std::string data(line);
    data += '\n';
    std::size_t sent = 0;
    while (sent < data.size()) {
        const ssize_t n = ::send(inputFd_, data.data() + sent, data.size() - sent, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        sent += static_cast<std::size_t>(n);
    }
    return true;
}

void Subprocess::closeInput() {
    if (inputFd_ < 0) return;
    ::close(inputFd_);
    inputFd_ = -1;
}

std::optional<int> Subprocess::waitFor(std::chrono::milliseconds time) {
    const int pid = pid_.load();
    if (pid <= 0) return -1;
    const auto deadline = std::chrono::steady_clock::now() + time;
    int status = 0;
    while (true) {
        const pid_t done = ::waitpid(pid, &status, WNOHANG);
        if (done == pid) break;
        if (done < 0 && errno != EINTR) { pid_ = -1; return -1; }
        if (std::chrono::steady_clock::now() >= deadline) return std::nullopt;
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    pid_ = -1;   // reaped: see wait()
    if (WIFEXITED(status))   return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return -WTERMSIG(status);
    return -1;
}

long Subprocess::readSome(const Stream& from, char* buffer, std::size_t size) {
    const int fd = from.messages ? messageFd_ : stdoutFd_;
    if (fd < 0) return 0;
    while (true) {
        const ssize_t n = ::read(fd, buffer, size);
        if (n < 0 && errno == EINTR) continue;   // a signal is not the end of the output
        return static_cast<long>(n);
    }
}

void Subprocess::kill() {
    const int pid = pid_.load();
    if (pid > 0) signalTree(pid, SIGTERM);
}

int Subprocess::wait() {
    const int pid = pid_.load();
    if (pid <= 0) return -1;
    int status = 0;
    ::waitpid(pid, &status, 0);
    // Reaped: forget the pid so a later kill()/destructor can never signal an
    // unrelated process that reused it.
    pid_ = -1;
    if (WIFEXITED(status))   return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return -WTERMSIG(status);
    return -1;
}

#endif

// ── Lines (both platforms) ───────────────────────────────────────────────────
// The output is read in blocks, not one byte per system call. A read returns
// what the pipe holds, without waiting for a full block, so a line is still
// given as soon as the process has written it.

bool Subprocess::readLine(std::string& line) { return readLineOf(output_, line); }
bool Subprocess::readMessageLine(std::string& line) { return readLineOf(messages_, line); }

bool Subprocess::readLineOf(Stream& from, std::string& line) {
    const auto take = [&](std::size_t length, std::size_t consumed) {
        line.assign(from.held, 0, length);
        line.erase(std::remove(line.begin(), line.end(), '\r'), line.end());
        from.held.erase(0, consumed);
        from.scanned = 0;
    };
    while (true) {
        const std::size_t newline = from.held.find('\n', from.scanned);
        if (newline != std::string::npos) {
            take(newline, newline + 1);
            return true;
        }
        from.scanned = from.held.size();

        char block[4096];
        const long n = readSome(from, block, sizeof(block));
        if (n <= 0) {
            // End of the stream: what is left without a newline is the last line.
            if (from.held.empty()) return false;
            take(from.held.size(), from.held.size());
            return true;
        }
        from.held.append(block, static_cast<std::size_t>(n));
    }
}

// ═══════════════════════════════════════════════════════════════════════════
// Shared
// ═══════════════════════════════════════════════════════════════════════════

int runToCompletion(const std::vector<std::string>& args,
                    const std::function<void(const std::string&)>& onLine,
                    const RunControl& control,
                    const std::filesystem::path& workDir,
                    RunReport* report) {
    if (report) *report = {};
    if (control.cancelled()) return kRunCancelled;

    auto sub = std::make_shared<Subprocess>();
    // Registered BEFORE start so the owner never misses a running process.
    if (control.onProcess) control.onProcess(sub);
    // Always unregister, whatever path leaves this function.
    struct Unregister {
        const RunControl& c;
        ~Unregister() { if (c.onProcess) c.onProcess(nullptr); }
    } unregister{control};

    if (!sub->start(args, workDir)) {
        if (report) report->launchError = sub->lastError();
        return kRunLaunchFailed;
    }
    if (report) report->started = true;
    // cancel may have been set (and the owner's kill() been a no-op) between
    // the check above and start().
    if (control.cancelled()) sub->kill();

    std::string line;
    while (sub->readLine(line)) {
        if (control.cancelled()) { sub->kill(); break; }
        if (onLine) onLine(line);
    }
    // Cancelled: not a plain wait(), which a child that ignores the signal
    // would never end.
    if (control.cancelled()) {
        sub->terminateAndReap();
        return kRunCancelled;
    }
    const int code = sub->wait();
    return control.cancelled() ? kRunCancelled : code;
}
