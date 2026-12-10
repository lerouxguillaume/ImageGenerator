#include "TrainHistory.hpp"

#include "TrainScreen.hpp"   // sameFolder

#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iterator>
#include <system_error>

#include <nlohmann/json.hpp>

namespace train {

namespace fs = std::filesystem;

namespace {

constexpr std::string_view kEpochsSuffix = "_epochs";

fs::path    pathOfUtf8(std::string_view s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string utf8Of(const fs::path& p) {
    const std::u8string u = p.u8string();
    return {u.begin(), u.end()};
}

std::string textOf(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

std::string firstLineOf(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    std::string line;
    std::getline(f, line);
    while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
    return line;
}

const char* outcomeId(RunOutcome outcome) {
    switch (outcome) {
        case RunOutcome::Done:    return "done";
        case RunOutcome::Stopped: return "stopped";
        case RunOutcome::Failed:  return "failed";
        case RunOutcome::Unknown: break;
    }
    return "";
}

RunOutcome outcomeOf(std::string_view id) {
    if (id == "done") return RunOutcome::Done;
    if (id == "stopped") return RunOutcome::Stopped;
    if (id == "failed") return RunOutcome::Failed;
    return RunOutcome::Unknown;
}

// What follows ` <flag> ` in a command, up to ` <next> ` (or to the end when
// `next` is empty or not there). A path may hold spaces: the command has no
// quotes, so a value ends where the flag after it starts.
std::string_view between(std::string_view command, std::string_view flag, std::string_view next) {
    const std::string open = " " + std::string(flag) + " ";
    const std::size_t at   = command.find(open);
    if (at == std::string_view::npos) return {};
    std::string_view rest = command.substr(at + open.size());
    if (!next.empty()) {
        const std::size_t end = rest.find(" " + std::string(next) + " ");
        if (end != std::string_view::npos) rest = rest.substr(0, end);
    }
    return rest;
}

std::uintmax_t sizeOf(const fs::path& file) {
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(file, ec);
    return ec ? 0 : size;
}

std::string whenWritten(const fs::path& file) {
    std::error_code ec;
    const fs::file_time_type written = fs::last_write_time(file, ec);
    if (ec) return {};
    const auto system = std::chrono::file_clock::to_sys(written);
    return timeText(std::chrono::system_clock::to_time_t(
        std::chrono::time_point_cast<std::chrono::system_clock::duration>(system)));
}

int lineCount(const fs::path& file) {
    std::ifstream f(file, std::ios::binary);
    int n = 0;
    for (std::string line; std::getline(f, line);)
        if (line.find_first_not_of(" \t\r") != std::string::npos) ++n;
    return n;
}

} // namespace

// ── What a run says of itself ────────────────────────────────────────────────

fs::path runRecordFile(const fs::path& loraDir, std::string_view name) {
    return epochsFolder(loraDir, name) / "run.json";
}

// "2026-12-10 14:32", the part of a time that a row shows.
constexpr std::size_t kMinuteLength = 16;

std::string timeText(std::time_t time) {
    std::tm tm{};
#if defined(_WIN32)
    localtime_s(&tm, &time);
#else
    localtime_r(&time, &tm);
#endif
    char buffer[24];
    std::strftime(buffer, sizeof(buffer), "%Y-%m-%d %H:%M:%S", &tm);
    return buffer;
}

RunRecord recordOf(const TrainRequest& request, std::string started) {
    RunRecord record;
    record.dataset = utf8Of(request.datasetFolder);
    record.modelId = request.modelId;
    record.trigger = request.settings.trigger;
    record.preset  = request.settings.preset == Preset::Character ? "character" : "outfit";
    record.steps   = stepsOf(request.settings);
    record.images  = static_cast<int>(request.images.size());
    record.started = std::move(started);
    return record;
}

std::string recordText(const RunRecord& record) {
    nlohmann::ordered_json j;
    j["dataset"]   = record.dataset;
    j["model"]     = record.modelId;
    j["trigger"]   = record.trigger;
    j["preset"]    = record.preset;
    j["steps"]     = record.steps;
    j["images"]    = record.images;
    j["started"]   = record.started;
    j["outcome"]   = outcomeId(record.outcome);
    j["stepsMade"] = record.stepsMade;
    j["seconds"]   = record.seconds;
    // A name that is not UTF-8 (a folder read from an old log) must not throw.
    return j.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) + "\n";
}

std::optional<RunRecord> recordFromText(std::string_view text) {
    const nlohmann::json j = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (!j.is_object()) return std::nullopt;
    const auto text_ = [&](const char* key) {
        const auto it = j.find(key);
        return it != j.end() && it->is_string() ? it->get<std::string>() : std::string();
    };
    const auto number = [&](const char* key) {
        const auto it = j.find(key);
        return it != j.end() && it->is_number_integer() ? std::max(0, it->get<int>()) : 0;
    };
    RunRecord record;
    record.dataset   = text_("dataset");
    record.modelId   = text_("model");
    record.trigger   = text_("trigger");
    record.preset    = text_("preset");
    record.steps     = number("steps");
    record.images    = number("images");
    record.started   = text_("started");
    record.outcome   = outcomeOf(text_("outcome"));
    record.stepsMade = number("stepsMade");
    record.seconds   = number("seconds");
    return record;
}

bool writeRunRecord(const fs::path& loraDir, std::string_view name, const RunRecord& record) {
    const fs::path file    = runRecordFile(loraDir, name);
    fs::path       partial = file;
    partial += ".partial";
    {
        const std::string text = recordText(record);
        std::ofstream f(partial, std::ios::binary | std::ios::trunc);
        f.write(text.data(), static_cast<std::streamsize>(text.size()));
        if (!f.flush()) return false;
    }
    std::error_code ec;
    fs::rename(partial, file, ec);
    if (ec) fs::remove(partial, ec);
    return !ec;
}

RunRecord recordFromLogCommand(std::string_view firstLine) {
    RunRecord record;
    if (!firstLine.starts_with("$ ")) return record;
    record.dataset = between(firstLine, "--images", "--image-list");
    record.trigger = between(firstLine, "--trigger", "");
    const std::string_view steps = between(firstLine, "--steps", "--trigger");
    int value = 0;
    const auto [end, ec] = std::from_chars(steps.data(), steps.data() + steps.size(), value);
    if (ec == std::errc{} && end == steps.data() + steps.size() && value > 0) record.steps = value;
    return record;
}

// ── The trainings of the LoRA folder ─────────────────────────────────────────

std::vector<RunEntry> listRuns(const fs::path& loraDir) {
    std::vector<RunEntry> runs;
    std::error_code ec;
    for (fs::directory_iterator it(loraDir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code is;
        if (!it->is_directory(is)) continue;
        const std::string folder = utf8Of(it->path().filename());
        if (folder.size() <= kEpochsSuffix.size() || !folder.ends_with(kEpochsSuffix)) continue;

        RunEntry run;
        run.name = folder.substr(0, folder.size() - kEpochsSuffix.size());
        const fs::path record = runRecordFile(loraDir, run.name);
        const fs::path log    = trainLogFile(loraDir, run.name);
        const fs::path images = imageListFile(loraDir, run.name);
        const std::vector<EpochFile> epochs = epochFiles(loraDir, run.name);
        const bool hasRecord = fs::is_regular_file(record, is), hasLog = fs::is_regular_file(log, is),
                   hasImages = fs::is_regular_file(images, is);
        // A folder of that name with nothing of a run in it is somebody's own.
        if (!hasRecord && !hasLog && !hasImages && epochs.empty()) continue;

        if (hasRecord) {
            if (std::optional<RunRecord> read = recordFromText(textOf(record))) {
                run.record   = std::move(*read);
                run.recorded = true;
            }
        }
        if (!run.recorded && hasLog) run.record = recordFromLogCommand(firstLineOf(log));
        if (run.record.images == 0 && hasImages) run.record.images = lineCount(images);
        run.when   = !run.record.started.empty() ? run.record.started : hasLog ? whenWritten(log) : std::string();
        run.files  = static_cast<int>(epochs.size());
        run.inList = fs::is_regular_file(loraFile(loraDir, run.name), is);
        if (run.inList) {
            const std::size_t kept = keptEpoch(loraDir, run.name, epochs);
            if (kept != kNoEpoch) run.kept = epochLabel(epochs[kept]);
        }
        for (const fs::path& file : runFilesToRemove(loraDir, run.name, RunRemoval::Everything)) run.bytes += sizeOf(file);
        for (const fs::path& file : runFilesToRemove(loraDir, run.name, RunRemoval::FilesOnly)) run.fileBytes += sizeOf(file);
        runs.push_back(std::move(run));
    }
    std::sort(runs.begin(), runs.end(), [](const RunEntry& a, const RunEntry& b) {
        if (a.when.empty() != b.when.empty()) return b.when.empty();
        if (a.when != b.when) return a.when > b.when;
        return a.name < b.name;
    });
    return runs;
}

RunGroups groupRuns(std::vector<RunEntry> runs, const fs::path& dataset) {
    RunGroups groups;
    for (RunEntry& run : runs) {
        if (run.record.dataset.empty()) groups.unknown.push_back(std::move(run));
        else if (sameFolder(pathOfUtf8(run.record.dataset), dataset)) groups.ofDataset.push_back(std::move(run));
    }
    return groups;
}

std::string sizeText(std::uintmax_t bytes) {
    constexpr std::uintmax_t kMb = 1024ull * 1024ull;
    if (bytes < kMb) return bytes == 0 ? "0 MB" : "under 1 MB";
    const std::uintmax_t mb = (bytes + kMb / 2) / kMb;
    if (mb < 1000) return std::to_string(mb) + " MB";
    const std::uintmax_t tenths = (bytes * 10 + kMb * 512) / (kMb * 1024);
    return std::to_string(tenths / 10) + "." + std::to_string(tenths % 10) + " GB";
}

std::string groupedNumber(int value) {
    std::string digits = std::to_string(value < 0 ? -static_cast<long long>(value) : value);
    for (std::size_t at = digits.size(); at > 3; at -= 3) digits.insert(at - 3, ",");
    return (value < 0 ? "-" : "") + digits;
}

std::string runFactsLine(const RunEntry& run) {
    std::string line;
    const auto add = [&](const std::string& part) { line += (line.empty() ? "" : ", ") + part; };
    // To the minute: the seconds are there for the order of the list.
    if (!run.when.empty()) add(run.when.substr(0, kMinuteLength));
    if (run.record.images > 0) add(std::to_string(run.record.images) + (run.record.images == 1 ? " image" : " images"));
    if (run.record.steps > 0) add(groupedNumber(run.record.steps) + (run.record.steps == 1 ? " step" : " steps"));
    if (!run.record.modelId.empty()) add("on " + run.record.modelId);
    return line.empty() ? "nothing is known of this training" : line;
}

std::string runStateLine(const RunEntry& run) {
    std::string line;
    const auto add = [&](const std::string& part) { line += (line.empty() ? "" : ", ") + part; };
    const auto at = [&] {
        if (run.record.stepsMade <= 0) return std::string(" before the first step");
        return " at step " + groupedNumber(run.record.stepsMade)
             + (run.record.steps > 0 ? " of " + groupedNumber(run.record.steps) : "");
    };
    const bool ended = run.record.outcome != RunOutcome::Unknown;
    if (run.record.outcome == RunOutcome::Stopped) add("stopped" + at());
    else if (run.record.outcome == RunOutcome::Failed) add("failed" + at());
    else if (run.recorded && !ended) add("did not end");

    const std::string files = std::to_string(run.files) + (run.files == 1 ? " file" : " files");
    if (run.inList) {
        if (run.files == 0) add("in the LoRA list, its files removed");
        else if (!run.kept.empty()) {
            // epochLabel's "10 of 10 (the last)" inside the brackets: "file 10 of 10, the last".
            constexpr std::string_view kLast = " (the last)";
            std::string kept = run.kept;
            if (kept.ends_with(kLast)) kept = kept.substr(0, kept.size() - kLast.size()) + ", the last";
            add("in the LoRA list (file " + kept + ")");
        }
        else add(files + ", in the LoRA list (none of these files)");
    } else {
        add(run.files == 0 ? "no file" : files);
        add("not in the LoRA list");
    }
    return line;
}

// ── Removing one ─────────────────────────────────────────────────────────────

std::vector<fs::path> runFilesToRemove(const fs::path& loraDir, std::string_view name, RunRemoval what) {
    std::vector<fs::path> files;
    std::error_code ec;
    if (name.empty() || !fs::is_directory(epochsFolder(loraDir, name), ec)) return files;
    for (const EpochFile& epoch : epochFiles(loraDir, name)) files.push_back(epoch.file);
    for (fs::path& file : sheetFiles(loraDir, name)) files.push_back(std::move(file));
    if (what == RunRemoval::FilesOnly) return files;
    for (const fs::path& file : {imageListFile(loraDir, name), trainLogFile(loraDir, name),
                                 runRecordFile(loraDir, name), loraFile(loraDir, name)})
        if (fs::is_regular_file(file, ec)) files.push_back(file);
    return files;
}

RemovedRun removeRun(const fs::path& loraDir, std::string_view name, RunRemoval what) {
    RemovedRun out;
    std::error_code ec;
    const fs::path folder = epochsFolder(loraDir, name);
    if (name.empty() || !fs::is_directory(folder, ec)) return out;   // no training of that name
    for (const fs::path& file : runFilesToRemove(loraDir, name, what)) {
        const std::uintmax_t size = sizeOf(file);
        if (fs::remove(file, ec) && !ec) {
            ++out.files;
            out.bytes += size;
        } else {
            out.failed.push_back(file);
        }
    }
    // The folders go only when nothing is left in them (fs::remove refuses one
    // that is not empty): a file the app did not write keeps its folder.
    for (const char* sub : {"sheet", "sheet.new"}) fs::remove(folder / sub, ec);
    if (what == RunRemoval::Everything) fs::remove(folder, ec);
    out.folderLeft = fs::exists(folder, ec);
    return out;
}

} // namespace train
