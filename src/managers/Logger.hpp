#pragma once
#include <cstdint>
#include <string>
#include <string_view>

// Simple append-only logger that writes timestamped lines to a file: one file
// per run of the app, in the `logs` folder, never written over
// (log/LogRetention.hpp: the names, what is kept). Call open() or
// openAtFirstLine() once at startup before any other method.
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
    // by main() before open(): the logger knows nothing of the build.
    static void setBuildLine(const std::string& line);
    // That line, "" before it is set: for the window's Settings page.
    static std::string buildLine();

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
    // claim, taken by main() before the log opens (platform::ExclusiveLock).
    // Not the first: the log's header says another one runs.
    static void setPrimaryInstance(bool primary);

    // The bytes of one file. A run that writes more goes on in its
    // `<run>.tail.log`, which starts again each time it is full: the log keeps
    // the start of the run, the tail its end.
    static constexpr std::uintmax_t kFileCap = 20ull * 1024 * 1024;

    struct Run {
        std::string    dir;              // the logs folder (made when missing)
        std::string    kind = "command"; // "window", or the command's name (nameRun)
        std::uintmax_t cap  = kFileCap;  // 0: no limit
        // Where the log files of the versions before the logs folder are
        // removed (Image_generator.log, Image_generator.<pid>.log, its .lock);
        // empty: nowhere.
        std::string    oldNamesDir;
    };

    // Opens the run's file, `<dir>/<start>_<kind>_<pid>.log`, held by a lock
    // that tells a later run it is in use; then removes the files of earlier
    // runs past what is kept (logfiles::prune), and the old names.
    static void open(const Run& run);

    // The same, put off until the first info(), warn() or error(): a run that
    // logs nothing (a command's help, a command line refused at once) makes no
    // file. Until then crashLine() writes to standard error only.
    static void openAtFirstLine(Run run);

    // The kind of a run that is not open yet (openAtFirstLine): the command's
    // name, once it is known. Nothing for a run already open.
    static void nameRun(std::string_view kind);

    // The log being written (its first file); empty while none is open.
    static std::string currentPath();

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

