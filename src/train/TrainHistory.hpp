#pragma once
#include "EpochSheet.hpp"
#include "TrainRun.hpp"

#include <cstdint>
#include <ctime>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

// The trainings that were run: what each one writes down about itself, the
// list of those in the LoRA folder, and what removing one removes. No window,
// no process: covered by domain_tests. The window's list is on the training
// page (TrainController), the command line's is train list and
// train delete.
namespace train {

// ── What a run says of itself ────────────────────────────────────────────────

// How a run ended. Unknown: it has not ended (it runs, or it went with the
// app), or it is a run from before the record existed.
enum class RunOutcome { Unknown, Done, Stopped, Failed };

// `<name>_epochs/run.json`, written by the trainer at the start of a run and
// again at its end. Without it nothing said which dataset a LoRA came from
// but the command at the top of train.log.
struct RunRecord {
    std::string dataset;     // the dataset's folder, UTF-8; empty: not known
    std::string modelId;     // the model of the list it was trained on; empty: not known
    std::string trigger;
    std::string preset;      // "character" | "outfit"; empty: not known
    int         steps  = 0;  // the length asked for; 0: not known
    int         images = 0;  // how many went in; 0: not known
    std::string started;     // "2026-12-10 14:32:05", the computer's own time (a record of before
                             // 2026-12-11 stops at the minute); empty: not known
    RunOutcome  outcome   = RunOutcome::Unknown;
    int         stepsMade = 0;   // at the end
    int         seconds   = 0;   // from the start to the end
    bool operator==(const RunRecord&) const = default;
};

std::filesystem::path runRecordFile(const std::filesystem::path& loraDir, std::string_view name);

// "2026-12-10 14:32:05": to the second, so that two trainings started in the
// same minute (one that failed, then the one that replaced it) are listed the
// newest first. A row shows it to the minute (runFactsLine).
std::string timeText(std::time_t time);

// The record of a run about to start.
RunRecord recordOf(const TrainRequest& request, std::string started);

std::string              recordText(const RunRecord& record);
// Nothing for a text that is not such a record. A field that is missing or of
// another type is left as "not known". Never throws.
std::optional<RunRecord> recordFromText(std::string_view text);

// Writes run.json, under another name first: a reader never sees half of it.
bool writeRunRecord(const std::filesystem::path& loraDir, std::string_view name, const RunRecord& record);

// A run from before the record: what the first line of its train.log (the
// command the trainer ran) says of it: the dataset, the length, the trigger
// word. A path is read as the bytes the log has, which on Windows are not
// UTF-8: a folder with letters outside ASCII may not be recognised.
RunRecord recordFromLogCommand(std::string_view firstLine);

// ── The trainings of the LoRA folder ─────────────────────────────────────────

struct RunEntry {
    std::string    name;
    RunRecord      record;            // run.json, else train.log's command, else empty
    bool           recorded = false;  // run.json was there and read
    std::string    when;              // record.started, else when train.log was last written; empty: not known
    int            files    = 0;      // the files of the run that are there (epochFiles)
    bool           inList   = false;  // `<name>.safetensors` is in the LoRA folder
    std::string    kept;              // which file of the run it is: epochLabel; empty: none of them
    std::uintmax_t bytes     = 0;     // what removing the training frees
    std::uintmax_t fileBytes = 0;     // what removing its files alone frees
    bool operator==(const RunEntry&) const = default;
};

// Every `<name>_epochs` folder of `loraDir` that holds something of a run
// (its record, its log, its list of images or one of its files), the newest
// first; those whose day is not known last, by name. Never throws.
std::vector<RunEntry> listRuns(const std::filesystem::path& loraDir);

// The page of a dataset shows its own trainings, then those nothing says the
// dataset of (so that nothing in the folder is hidden). A training of another
// dataset is on that dataset's page.
struct RunGroups {
    std::vector<RunEntry> ofDataset;
    std::vector<RunEntry> unknown;
};
RunGroups groupRuns(std::vector<RunEntry> runs, const std::filesystem::path& dataset);

// "935 MB", "1.2 GB", "under 1 MB".
std::string sizeText(std::uintmax_t bytes);
// "2,300".
std::string groupedNumber(int value);

// "2026-12-10 14:32, 34 images, 2,300 steps, on animagine-xl-4.0": what is
// known of it, and "nothing is known of this training" when nothing is.
std::string runFactsLine(const RunEntry& run);
// "in the LoRA list (file 8 of 10)", "in the LoRA list (file 10 of 10, the
// last)", "stopped at step 460 of 2,300, 2 files, not in the LoRA list",
// "failed before the first step, no file, not in the LoRA list", "in the LoRA
// list, its files removed".
std::string runStateLine(const RunEntry& run);

// ── Removing one ─────────────────────────────────────────────────────────────

enum class RunRemoval {
    Everything,   // the training: its files, its sheet, its log and record, and the LoRA of the list
    FilesOnly,    // the files of the epochs and the sheet: the LoRA of the list, the log and the record stay
};

// The files that would go. Only files the app wrote, by their names: anything
// else in the run's folder stays, and the folder with it. Empty when there is
// no run's folder of that name: a LoRA that comes from elsewhere is never one
// of them.
std::vector<std::filesystem::path> runFilesToRemove(const std::filesystem::path& loraDir, std::string_view name,
                                                    RunRemoval what);

struct RemovedRun {
    int            files = 0;         // how many went
    std::uintmax_t bytes = 0;
    std::vector<std::filesystem::path> failed;   // those that could not be removed
    bool           folderLeft = false;           // the run's folder is still there
    bool operator==(const RemovedRun&) const = default;
};
// Removes them, then the folders that are left empty. Never throws.
RemovedRun removeRun(const std::filesystem::path& loraDir, std::string_view name, RunRemoval what);

} // namespace train
