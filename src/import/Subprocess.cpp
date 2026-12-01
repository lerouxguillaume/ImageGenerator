#include "Subprocess.hpp"

#ifdef _WIN32
// ═══════════════════════════════════════════════════════════════════════════
// Windows implementation
// ═══════════════════════════════════════════════════════════════════════════
#include <sstream>

Subprocess::~Subprocess() {
    kill();
    if (hStdoutRead_ != INVALID_HANDLE_VALUE) CloseHandle(hStdoutRead_);
    if (hProcess_    != INVALID_HANDLE_VALUE) CloseHandle(hProcess_);
}

static std::string buildCommandLine(const std::vector<std::string>& args) {
    // Simple quoting: wrap each arg in double quotes, escape inner quotes.
    std::string cmd;
    for (const auto& arg : args) {
        cmd += '"';
        for (char c : arg) {
            if (c == '"') cmd += '\\';
            cmd += c;
        }
        cmd += "\" ";
    }
    return cmd;
}

bool Subprocess::start(const std::vector<std::string>& args,
                       const std::filesystem::path& workDir) {
    if (args.empty()) return false;

    SECURITY_ATTRIBUTES sa{};
    sa.nLength              = sizeof(sa);
    sa.bInheritHandle       = TRUE;

    HANDLE hWrite = INVALID_HANDLE_VALUE;
    if (!CreatePipe(&hStdoutRead_, &hWrite, &sa, 0)) return false;
    SetHandleInformation(hStdoutRead_, HANDLE_FLAG_INHERIT, 0);

    // Open NUL as stdin so child processes (including Python's own internal
    // subprocesses, e.g. venv spawning pip) get a valid, inheritable stdin
    // handle.  Passing INVALID_HANDLE_VALUE causes WinError 6 when Python 3.12+
    // tries to duplicate the handle into its own child processes.
    HANDLE hNullIn = CreateFileA("nul", GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE, &sa,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);

    STARTUPINFOA si{};
    si.cb         = sizeof(si);
    si.dwFlags    = STARTF_USESTDHANDLES;
    si.hStdOutput = hWrite;
    si.hStdError  = hWrite;
    si.hStdInput  = (hNullIn != INVALID_HANDLE_VALUE) ? hNullIn : nullptr;

    std::string cmd = buildCommandLine(args);

    // Keep wdStr alive for the duration of CreateProcessA — workDir.string()
    // returns a temporary which would be destroyed before the call otherwise.
    const std::string wdStr = workDir.empty() ? std::string{} : workDir.string();
    const char* wd = wdStr.empty() ? nullptr : wdStr.c_str();

    PROCESS_INFORMATION pi{};
    BOOL ok = CreateProcessA(
        nullptr, cmd.data(), nullptr, nullptr,
        TRUE, CREATE_NO_WINDOW, nullptr, wd, &si, &pi);

    CloseHandle(hWrite);
    if (hNullIn != INVALID_HANDLE_VALUE) CloseHandle(hNullIn);

    if (!ok) {
        lastError_ = static_cast<int>(GetLastError());
        CloseHandle(hStdoutRead_);
        hStdoutRead_ = INVALID_HANDLE_VALUE;
        return false;
    }

    hProcess_ = pi.hProcess;
    CloseHandle(pi.hThread);
    started_ = true;
    return true;
}

bool Subprocess::readLine(std::string& line) {
    if (hStdoutRead_ == INVALID_HANDLE_VALUE) return false;

    char c;
    DWORD bytesRead;
    while (true) {
        if (!ReadFile(hStdoutRead_, &c, 1, &bytesRead, nullptr) || bytesRead == 0) {
            if (!lineBuf_.empty()) {
                line = std::move(lineBuf_);
                lineBuf_.clear();
                return true;
            }
            return false;
        }
        if (c == '\r') continue;
        if (c == '\n') {
            line = std::move(lineBuf_);
            lineBuf_.clear();
            return true;
        }
        lineBuf_ += c;
    }
}

void Subprocess::kill() {
    if (hProcess_ != INVALID_HANDLE_VALUE)
        TerminateProcess(hProcess_, 1);
}

int Subprocess::wait() {
    if (hProcess_ == INVALID_HANDLE_VALUE) return -1;
    WaitForSingleObject(hProcess_, INFINITE);
    DWORD code = static_cast<DWORD>(-1);
    GetExitCodeProcess(hProcess_, &code);
    return static_cast<int>(code);
}

#else
// ═══════════════════════════════════════════════════════════════════════════
// POSIX implementation
// ═══════════════════════════════════════════════════════════════════════════
#include <cerrno>
#include <csignal>
#include <sys/wait.h>
#include <unistd.h>

Subprocess::~Subprocess() {
    if (stdoutFd_ >= 0) ::close(stdoutFd_);
    if (pid_ <= 0) return;   // already reaped by wait()

    // Still running (cancel / early exit): terminate and REAP it, so no zombie
    // is left behind. Escalate to SIGKILL if it ignores SIGTERM.
    ::kill(pid_, SIGTERM);
    for (int i = 0; i < 50; ++i) {                       // up to ~500 ms
        if (::waitpid(pid_, nullptr, WNOHANG) != 0) { pid_ = -1; return; }
        ::usleep(10'000);
    }
    ::kill(pid_, SIGKILL);
    ::waitpid(pid_, nullptr, 0);
    pid_ = -1;
}

bool Subprocess::start(const std::vector<std::string>& args,
                       const std::filesystem::path& workDir) {
    if (args.empty()) return false;

    int pipefd[2];
    if (::pipe(pipefd) != 0) return false;

    pid_t child = ::fork();
    if (child < 0) {
        ::close(pipefd[0]);
        ::close(pipefd[1]);
        return false;
    }

    if (child == 0) {
        // Child: redirect stdout + stderr to write end of pipe
        ::close(pipefd[0]);
        ::dup2(pipefd[1], STDOUT_FILENO);
        ::dup2(pipefd[1], STDERR_FILENO);
        ::close(pipefd[1]);

        if (!workDir.empty() && ::chdir(workDir.c_str()) != 0)
            ::_exit(127);

        std::vector<char*> argv;
        std::vector<std::string> copy = args;
        for (auto& a : copy) argv.push_back(a.data());
        argv.push_back(nullptr);

        ::execvp(argv[0], argv.data());
        ::_exit(127);
    }

    // Parent
    ::close(pipefd[1]);
    pid_      = child;
    stdoutFd_ = pipefd[0];
    started_  = true;
    return true;
}

bool Subprocess::readLine(std::string& line) {
    if (stdoutFd_ < 0) return false;

    char c;
    while (true) {
        ssize_t n = ::read(stdoutFd_, &c, 1);
        if (n <= 0) {
            if (!lineBuf_.empty()) {
                line = std::move(lineBuf_);
                lineBuf_.clear();
                return true;
            }
            return false;
        }
        if (c == '\n') {
            line = std::move(lineBuf_);
            lineBuf_.clear();
            return true;
        }
        if (c != '\r') lineBuf_ += c;
    }
}

void Subprocess::kill() {
    if (pid_ > 0) ::kill(pid_, SIGTERM);
}

int Subprocess::wait() {
    if (pid_ <= 0) return -1;
    int status = 0;
    ::waitpid(pid_, &status, 0);
    // Reaped: forget the pid so a later kill()/destructor can never signal an
    // unrelated process that reused it.
    pid_ = -1;
    if (WIFEXITED(status))   return WEXITSTATUS(status);
    if (WIFSIGNALED(status)) return -WTERMSIG(status);
    return -1;
}

#endif
