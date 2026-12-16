#include "Trash.hpp"

#include "ImageMetadata.hpp"
#include "OutputGallery.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdint>
#include <ctime>
#include <fstream>
#include <map>
#include <system_error>
#include <vector>

namespace gallery {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

std::int64_t unixSeconds(std::chrono::system_clock::time_point t) {
    return std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
}

std::string utcText(std::chrono::system_clock::time_point t) {
    const std::time_t time = std::chrono::system_clock::to_time_t(t);
    // Not std::gmtime: it returns a buffer shared by every thread.
    std::tm tm{};
#if defined(_WIN32)
    gmtime_s(&tm, &time);
#else
    gmtime_r(&time, &tm);
#endif
    char text[32];
    std::strftime(text, sizeof text, "%Y-%m-%dT%H:%M:%SZ", &tm);
    return text;
}

// A file's own date in seconds since 1970; 0 when it cannot be read.
std::int64_t fileSeconds(const fs::path& file) {
    std::error_code ec;
    const auto t = fs::last_write_time(file, ec);
    if (ec) return 0;
    return unixSeconds(std::chrono::time_point_cast<std::chrono::system_clock::duration>(
        std::chrono::file_clock::to_sys(t)));
}

bool appendLine(const fs::path& outputDir, const json& line) {
    std::ofstream out(trashDir(outputDir) / kDeletionsFile, std::ios::app | std::ios::binary);
    if (!out) return false;
    // Bytes that are not UTF-8 (a file name in a legacy code page) are replaced.
    out << line.dump(-1, ' ', false, json::error_handler_t::replace) << "\n";
    return static_cast<bool>(out);
}

struct Line {
    std::string  action, file, trashed;
    std::int64_t at       = 0;   // "unix"
    std::int64_t fileTime = 0;
};

// The record's lines in order; one that is not an object of this shape is left out.
std::vector<Line> readLines(const fs::path& outputDir) {
    std::vector<Line> lines;
    std::ifstream in(trashDir(outputDir) / kDeletionsFile, std::ios::binary);
    std::string text;
    while (std::getline(in, text)) {
        const json j = json::parse(text, nullptr, /*allow_exceptions=*/false);
        if (!j.is_object()) continue;
        Line line;
        const auto str = [&](const char* key, std::string& out) {
            if (const auto v = j.find(key); v != j.end() && v->is_string()) out = v->get<std::string>();
        };
        const auto num = [&](const char* key, std::int64_t& out) {
            if (const auto v = j.find(key); v != j.end() && v->is_number_integer()) out = v->get<std::int64_t>();
        };
        str("action", line.action);
        str("file", line.file);
        str("trashed", line.trashed);
        num("unix", line.at);
        num("fileTime", line.fileTime);
        // A name only: nothing outside the trash is ever reached through the record.
        if (line.trashed.empty() || fs::path(line.trashed).filename().string() != line.trashed) continue;
        if (line.file.empty() || fs::path(line.file).filename().string() != line.file) continue;
        if (line.action != "deleted" && line.action != "restored") continue;
        lines.push_back(std::move(line));
    }
    return lines;
}

// The last line of each name of the trash.
std::map<std::string, Line> lastByTrashed(const std::vector<Line>& lines) {
    std::map<std::string, Line> last;
    for (const Line& line : lines) last[line.trashed] = line;
    return last;
}

bool isRegularFile(const fs::path& file) {
    std::error_code ec;
    return fs::is_regular_file(file, ec);
}

} // namespace

fs::path trashDir(const fs::path& outputDir) { return outputDir / kTrashFolder; }

Deleted deleteImage(const fs::path& file, const fs::path& outputDir,
                    std::chrono::system_clock::time_point now) {
    Deleted out;
    std::error_code ec;
    // Nothing at that path, wherever it points: said as such, not as a file of
    // another folder (QA pass 35).
    if (!fs::exists(file, ec)) {
        out.error = "the file is not there";
        return out;
    }
    if (!isDirectChild(file, outputDir)) {
        out.refused = true;
        return out;
    }
    const fs::path source = fs::weakly_canonical(file, ec);
    if (ec || !isRegularFile(source)) {
        out.error = "the file is not there";
        return out;
    }
    out.name = source.filename().string();

    // Read before the move: the data goes in the record's line.
    std::optional<GenerationRecord> record;
    try {
        record = readRecord(source);
    } catch (const std::exception&) {   // NOLINT(bugprone-empty-catch): not a readable PNG, deleted without its data
    }
    const std::int64_t fileTime = fileSeconds(source);

    const fs::path trash = trashDir(outputDir);
    fs::create_directories(trash, ec);
    if (ec) {
        out.error = "the trash folder could not be made: " + ec.message();
        return out;
    }
    // A name already in the trash (an image of another tool deleted twice
    // under the same name): a number after it.
    fs::path target = trash / source.filename();
    for (int n = 2; fs::exists(target, ec); ++n)
        target = trash / (source.stem().string() + "_" + std::to_string(n) + source.extension().string());
    fs::rename(source, target, ec);
    if (ec) {
        out.error = ec.message();
        return out;
    }
    out.ok      = true;
    out.trashed = target.string();

    json line = {{"time", utcText(now)},
                 {"unix", unixSeconds(now)},
                 {"action", "deleted"},
                 {"file", out.name},
                 {"trashed", target.filename().string()},
                 {"fileTime", fileTime}};
    if (record) {
        const json data = json::parse(recordToJson(*record), nullptr, /*allow_exceptions=*/false);
        if (data.is_object()) line["record"] = data;
    }
    out.recorded = appendLine(outputDir, line);
    return out;
}

namespace {

// `name`: null for an image of any name.
std::optional<Trashed> lastOf(const fs::path& outputDir, const std::string* name) {
    const std::vector<Line> lines = readLines(outputDir);
    const std::map<std::string, Line> last = lastByTrashed(lines);
    for (auto it = lines.rbegin(); it != lines.rend(); ++it) {
        if (it->action != "deleted" || (name && it->file != *name)) continue;
        const auto now = last.find(it->trashed);
        if (now == last.end() || now->second.action != "deleted") continue;   // taken back since
        const fs::path trashed = trashDir(outputDir) / it->trashed;
        if (!isRegularFile(trashed)) continue;                                 // emptied since
        return Trashed{it->file, trashed.string()};
    }
    return std::nullopt;
}

} // namespace

std::optional<Trashed> lastDeleted(const fs::path& outputDir) { return lastOf(outputDir, nullptr); }
std::optional<Trashed> lastDeleted(const fs::path& outputDir, const std::string& name) {
    return lastOf(outputDir, &name);
}

std::vector<InTrash> inTrash(const fs::path& outputDir) {
    std::vector<InTrash> out;
    for (const auto& [trashed, line] : lastByTrashed(readLines(outputDir))) {
        const fs::path file = trashDir(outputDir) / trashed;
        if (line.action != "deleted" || !isRegularFile(file)) continue;
        const std::chrono::sys_time<std::chrono::seconds> at{std::chrono::seconds(line.at)};
        out.push_back({{file.string(), trashed,
                        std::chrono::time_point_cast<fs::file_time_type::duration>(std::chrono::file_clock::from_sys(at))},
                       line.file});
    }
    std::sort(out.begin(), out.end(),
              [](const InTrash& a, const InTrash& b) { return listedBefore(a.image, b.image); });
    return out;
}

Restored restoreLastDeleted(const fs::path& outputDir, std::chrono::system_clock::time_point now) {
    const std::optional<Trashed> last = lastDeleted(outputDir);
    if (last) return restore(*last, outputDir, now);
    Restored none;
    none.error = "nothing to restore";
    return none;
}

Restored restore(const Trashed& image, const fs::path& outputDir, std::chrono::system_clock::time_point now) {
    Restored       out;
    const fs::path target = outputDir / image.name;
    std::error_code ec;
    if (fs::exists(target, ec)) {
        out.error = "an image named " + image.name + " is in the output folder";
        return out;
    }
    fs::rename(image.trashed, target, ec);
    if (ec) {
        out.error = ec.message();
        return out;
    }
    out.ok   = true;
    out.path = target.string();
    appendLine(outputDir, {{"time", utcText(now)},
                           {"unix", unixSeconds(now)},
                           {"action", "restored"},
                           {"file", image.name},
                           {"trashed", fs::path(image.trashed).filename().string()}});
    return out;
}

int emptyTrash(const fs::path& outputDir, std::chrono::system_clock::time_point now,
               std::chrono::seconds kept) {
    const std::map<std::string, Line> last = lastByTrashed(readLines(outputDir));
    const std::int64_t limit = unixSeconds(now) - kept.count();
    int removed = 0;
    for (const auto& [name, line] : last) {
        if (line.action != "deleted" || line.at > limit) continue;
        const fs::path file = trashDir(outputDir) / name;
        std::error_code ec;
        if (isRegularFile(file) && fs::remove(file, ec) && !ec) ++removed;
    }
    return removed;
}

} // namespace gallery
