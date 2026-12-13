#include "LogRetention.hpp"

#include "../platform/ExclusiveLock.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <functional>
#include <map>
#include <system_error>

namespace logfiles {
namespace {

bool isDigit(char c) { return c >= '0' && c <= '9'; }
bool isKindChar(char c) { return (c >= 'a' && c <= 'z') || isDigit(c) || c == '-'; }

// "YYYY-MM-DD_HH-MM-SS": 19 characters.
constexpr std::size_t kStampLength = 19;

bool isStamp(std::string_view s) {
    if (s.size() != kStampLength) return false;
    for (std::size_t i = 0; i < kStampLength; ++i) {
        const char c = s[i];
        const bool sep = i == 4 || i == 7 || i == 13 || i == 16;
        if (i == 10 ? c != '_' : sep ? c != '-' : !isDigit(c)) return false;
    }
    return true;
}

bool endsWith(std::string_view s, std::string_view end) {
    return s.size() >= end.size() && s.substr(s.size() - end.size()) == end;
}

int numberAt(std::string_view s, std::size_t at, std::size_t length) {
    int n = 0;
    for (std::size_t i = at; i < at + length; ++i) n = n * 10 + (s[i] - '0');
    return n;
}

} // namespace

std::string runName(const std::tm& localStart, std::string_view kind, unsigned long pid) {
    char stamp[32];
    const std::size_t n = std::strftime(stamp, sizeof(stamp), "%Y-%m-%d_%H-%M-%S", &localStart);
    return std::string(stamp, n) + "_" + kindOf(kind) + "_" + std::to_string(pid);
}

std::string kindOf(std::string_view command) {
    std::string kind;
    for (const char c : command) {
        const char lower = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const char put   = isKindChar(lower) ? lower : '-';
        if (put == '-' && (kind.empty() || kind.back() == '-')) continue;   // no `-` first or twice
        kind += put;
    }
    while (!kind.empty() && kind.back() == '-') kind.pop_back();
    return kind.empty() ? std::string("command") : kind;
}

std::optional<std::string> runOf(std::string_view fileName) {
    std::string_view run;
    for (const std::string_view ext : {kTailExt, kLogExt, kDumpExt}) {   // the tail before the plain log
        if (endsWith(fileName, ext)) {
            run = fileName.substr(0, fileName.size() - ext.size());
            break;
        }
    }
    // stamp _ kind _ pid
    if (run.size() < kStampLength + 4 || !isStamp(run.substr(0, kStampLength)) || run[kStampLength] != '_')
        return std::nullopt;
    const std::size_t lastUnderscore = run.rfind('_');
    if (lastUnderscore <= kStampLength + 1 || lastUnderscore + 1 >= run.size()) return std::nullopt;
    const std::string_view kind = run.substr(kStampLength + 1, lastUnderscore - kStampLength - 1);
    const std::string_view pid  = run.substr(lastUnderscore + 1);
    if (!std::all_of(kind.begin(), kind.end(), isKindChar) || !std::all_of(pid.begin(), pid.end(), isDigit))
        return std::nullopt;
    return std::string(run);
}

std::optional<std::time_t> startOf(std::string_view run) {
    if (run.size() < kStampLength || !isStamp(run.substr(0, kStampLength))) return std::nullopt;
    std::tm tm{};
    tm.tm_year  = numberAt(run, 0, 4) - 1900;
    tm.tm_mon   = numberAt(run, 5, 2) - 1;
    tm.tm_mday  = numberAt(run, 8, 2);
    tm.tm_hour  = numberAt(run, 11, 2);
    tm.tm_min   = numberAt(run, 14, 2);
    tm.tm_sec   = numberAt(run, 17, 2);
    tm.tm_isdst = -1;
    const std::time_t t = std::mktime(&tm);
    if (t == static_cast<std::time_t>(-1)) return std::nullopt;
    return t;
}

std::vector<std::string> filesToRemove(const std::vector<Seen>& files, const std::set<std::string>& inUse,
                                       std::time_t now, const Limits& limits) {
    struct Run {
        std::vector<std::string> files;
        std::uintmax_t           bytes   = 0;
        bool                     guarded = false;   // the newest, or in use: never removed
        bool                     kept    = true;
    };
    std::map<std::string, Run, std::greater<>> runs;   // newest first: the names sort by their start
    for (const Seen& f : files) {
        if (const auto run = runOf(f.name)) {
            Run& r = runs[*run];
            r.files.push_back(f.name);
            r.bytes += f.size;
        }
    }
    std::vector<std::pair<const std::string, Run>*> order;   // newest first
    order.reserve(runs.size());
    for (auto& entry : runs) order.push_back(&entry);
    for (std::size_t i = 0; i < order.size(); ++i) {
        Run& r    = order[i]->second;
        r.guarded = static_cast<int>(i) < limits.keepNewest || inUse.contains(order[i]->first);
    }

    // Too old.
    const std::time_t maxAge = static_cast<std::time_t>(limits.maxDays) * 24 * 60 * 60;
    for (auto* entry : order) {
        Run& r = entry->second;
        if (r.guarded) continue;
        const auto start = startOf(entry->first);
        if (start && now - *start > maxAge) r.kept = false;
    }
    // Too many.
    int counted = 0;
    for (auto* entry : order) {
        Run& r = entry->second;
        if (!r.kept) continue;
        if (++counted > limits.maxRuns && !r.guarded) {
            r.kept = false;
            --counted;
        }
    }
    // Too heavy: the oldest go first.
    std::uintmax_t total = 0;
    for (auto* entry : order)
        if (entry->second.kept) total += entry->second.bytes;
    for (auto it = order.rbegin(); it != order.rend() && total > limits.maxBytes; ++it) {
        Run& r = (*it)->second;
        if (!r.kept || r.guarded) continue;
        r.kept = false;
        total -= r.bytes;
    }

    std::vector<std::string> out;
    for (auto* entry : order)
        if (!entry->second.kept) out.insert(out.end(), entry->second.files.begin(), entry->second.files.end());
    return out;
}

Pruned prune(const std::filesystem::path& dir, std::time_t now, const Limits& limits) {
    Pruned pruned;
    std::error_code ec;
    std::vector<Seen> files;
    for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code entryError;
        if (!it->is_regular_file(entryError)) continue;
        const std::uintmax_t size = it->file_size(entryError);
        files.push_back({it->path().filename().string(), entryError ? 0 : size});
    }
    // A run whose process lives holds the lock of its log's path.
    std::set<std::string> inUse;
    for (const Seen& f : files) {
        const auto run = runOf(f.name);
        if (!run || f.name != *run + std::string(kLogExt)) continue;
        if (platform::ExclusiveLock::tryTake(dir / f.name).state() != platform::ExclusiveLock::State::Taken)
            inUse.insert(*run);
    }
    const std::vector<std::string> gone = filesToRemove(files, inUse, now, limits);
    for (const std::string& name : gone) {
        std::error_code removeError;
        const std::uintmax_t size = std::filesystem::file_size(dir / name, removeError);
        if (std::filesystem::remove(dir / name, removeError) && !removeError) {
            ++pruned.files;
            pruned.bytes += size;
        }
    }
    return pruned;
}

} // namespace logfiles
