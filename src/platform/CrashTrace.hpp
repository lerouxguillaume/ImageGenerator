#pragma once
// What a crash leaves on Windows (the log's design of 2026-12-13, part E): a `[CRASH]`
// line with the exception, the module and the offset it came from, and a
// minidump beside the run's log (`logs/<run>.dmp`), which the retention removes
// with its run.
//
// Why a filter of our own: MinGW's start installs one that turns an exception
// into a signal (std::signal in main.cpp), but a library loaded later (CUDA,
// the driver) may put its own in its place, and the crash on close of QA pass
// 35b left an Application Error and no `[CRASH]` line. ensureInstalled() puts
// ours back and says it had been replaced. Out of reach of any handler in the
// process: a "fast fail" (heap corruption 0xC0000374, a stack buffer overrun),
// which Windows ends at once; the Application Error of the event log has it.
//
// On Linux every function but formatLine does nothing: the signals cover it.
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string_view>

namespace crashtrace {

// What the `[CRASH]` line says (after its prefix, Logger::crashLine).
struct Seen {
    std::uint32_t    code = 0;              // the exception's code (0xC0000005...)
    // An access violation's: 0 read, 1 write, 8 execution; -1 when unknown.
    int              accessKind    = -1;
    std::uint64_t    accessAddress = 0;
    std::string_view module;                // its file name; empty when unknown
    std::uint64_t    offset = 0;            // in the module
    unsigned long    thread = 0;
    std::string_view dumpName;              // the minidump's file name; empty: none
};

// The line into `out` (at most `size` bytes, ended by a 0); its length. No
// allocation: it is called inside the filter, where the heap may be broken.
// "exception 0xC0000005 (access violation, writing 0x0) in nvcuda64.dll+0x1a2b3c,
// thread 4321; minidump <name>"
std::size_t formatLine(const Seen& seen, char* out, std::size_t size) noexcept;

// Once, in main(), after the signals: dbghelp loaded, the thread that writes a
// minidump started (a stack overflow leaves the crashed thread no stack for
// it), the filter installed.
void install();

// Puts the filter back when something put its own in its place, and says so
// in the log (once). At the start and the end of each job and after the
// window's first frame: the libraries of the card load during the first run.
void ensureInstalled();

// Where the minidump of this run goes (the logger, when it opens the run).
void setDumpPath(const std::filesystem::path& path);

} // namespace crashtrace
