#pragma once
// The log files of the app's runs: their names, and which are removed when a
// run starts (the log's design of 2026-12-13, parts B and C). One file per run in the
// `logs` folder, never written over, named by when the run started, what it
// is and its process; what belongs to one run (its log, the tail of a long
// one, a crash's minidump) shares that name and goes together.
// The rule (filesToRemove) is headless: domain_tests run it on lists.
#include <cstdint>
#include <ctime>
#include <filesystem>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

namespace logfiles {

// "2026-12-13_17-49-16_generate_133320": the start in local time, the kind
// (kindOf), the process id. The log is `<run>.log`.
std::string runName(const std::tm& localStart, std::string_view kind, unsigned long pid);

// A command's name as a run's kind: small letters, digits and `-` only
// ("train start" -> "train-start"); "command" when nothing is left.
std::string kindOf(std::string_view command);

// The files of a run: the log, the tail of a long one, a crash's minidump.
inline constexpr std::string_view kLogExt  = ".log";
inline constexpr std::string_view kTailExt = ".tail.log";
inline constexpr std::string_view kDumpExt = ".dmp";

// The run a file of the folder belongs to; nothing for a file that is no
// run's (a file of the user's is never touched).
std::optional<std::string> runOf(std::string_view fileName);

// When a run started (local time), from its name.
std::optional<std::time_t> startOf(std::string_view run);

struct Limits {
    int            keepNewest = 5;     // always kept, whatever their age and size
    int            maxRuns    = 30;
    int            maxDays    = 14;
    std::uintmax_t maxBytes   = 200ull * 1024 * 1024;
};

struct Seen {
    std::string    name;   // the file's name in the folder
    std::uintmax_t size = 0;
};

// The files to remove: those of the runs past what is kept. A run in use
// (`inUse`, run names) is never removed and counts as kept. In order: the
// keepNewest newest are kept; then a run older than maxDays goes; then those
// past the maxRuns newest; then the oldest until the kept runs weigh at most
// maxBytes. A file that is no run's is not looked at.
std::vector<std::string> filesToRemove(const std::vector<Seen>& files, const std::set<std::string>& inUse,
                                       std::time_t now, const Limits& limits = {});

// The rule on a folder: the runs whose log is held by its process (the lock
// each run holds on its log's path, platform::ExclusiveLock) are in use.
// Never throws; a file that cannot be removed is passed over.
struct Pruned {
    int            files = 0;
    std::uintmax_t bytes = 0;
};
Pruned prune(const std::filesystem::path& dir, std::time_t now, const Limits& limits = {});

} // namespace logfiles
