#pragma once
#include <string>

// Simple append-only logger that writes timestamped lines to a file.
// Call init() once at startup before any other method.
// All methods are safe to call from multiple threads (internally synchronised).
//
// A line: "[YYYY-MM-DD HH:MM:SS.mmm][INFO] msg", and from a thread that has a
// tag "[YYYY-MM-DD HH:MM:SS.mmm][INFO][tag] msg" (ThreadTag): a QA report then
// says which job a line belongs to when several threads log at once. Each line
// is flushed, so that the last one before a crash is in the file.
class Logger {
public:
    // The line that says which build writes the log (the text of --version),
    // written under the header of each log file opened after this call. Set
    // by main() before init(): the logger knows nothing of the build.
    static void setBuildLine(const std::string& line);

    // Names the lines the current thread logs while it lives ("job 3",
    // "import", "thumbs"), then puts back the tag of before. The window's
    // thread has none. On the thread's own stack only.
    class ThreadTag {
    public:
        explicit ThreadTag(std::string tag);
        ~ThreadTag();
        ThreadTag(const ThreadTag&)            = delete;
        ThreadTag& operator=(const ThreadTag&) = delete;
    private:
        std::string before_;
    };

    // Whether this process is the first live one of the app: the instance
    // claim, taken by main() before init() (platform::ExclusiveLock). Not the
    // first: init() writes to "<stem>.<pid><ext>", and isPrimaryInstance()
    // says so.
    static void setPrimaryInstance(bool primary);

    // Open (or create) the log file at path. Truncates any existing content —
    // unless this is not the first instance (setPrimaryInstance), in which case
    // it writes to "<stem>.<pid><ext>" instead of clobbering the first one's.
    static void init(const std::string& path);

    // The same, put off until the first info(), warn() or error(): a run that
    // logs nothing (a command's help, a command line refused at once) leaves
    // the file of the run before as it is. Until then crashLine() writes to
    // standard error only.
    static void initAtFirstLine(const std::string& path);

    // Append an [INFO] line: "[YYYY-MM-DD HH:MM:SS.mmm][INFO] msg\n"
    static void info(const std::string& msg);

    // Append a [WARN] line: "[YYYY-MM-DD HH:MM:SS.mmm][WARN] msg\n". For what the
    // run goes on from but the user should know (a setting not applied, data
    // not written). To standard output, like info().
    static void warn(const std::string& msg);

    // Append an [ERROR] line: "[YYYY-MM-DD HH:MM:SS.mmm][ERROR] msg\n"
    static void error(const std::string& msg);

    // For a signal handler: appends "[CRASH] text\n" to the log file and to
    // standard error with plain writes, taking no lock (the thread that crashed
    // may be the one that holds the logger's). `text` is a fixed string; the
    // line has no timestamp, building one is not allowed there.
    static void crashLine(const char* text) noexcept;

    // False for an instance started while another one runs
    // (setPrimaryInstance); true until it is told.
    static bool isPrimaryInstance();
};

