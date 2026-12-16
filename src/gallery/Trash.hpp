#pragma once
#include "OutputGallery.hpp"

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

// Delete in the gallery: the image goes to a trash folder inside the output
// folder, from which it can come back, and a line is added to a record of
// deletions. The record is what tells which images were not kept (the agent's
// preferences, roadmap.md): it holds the image's generation data, because the
// file itself goes when the trash is emptied. Headless; the window and the
// command line call the same functions.
namespace gallery {

// `<output folder>/trash/`: not listed by scan(), which reads the folder only.
inline constexpr const char* kTrashFolder = "trash";
// In the trash folder; emptying leaves it. One JSON object per line:
//   time      when, UTC ("2026-12-11T12:00:00Z"); unix: the same in seconds
//   action    "deleted" or "restored"
//   file      the image's name in the output folder
//   trashed   its name in the trash (the same, or with a number when taken)
//   fileTime  the image's own date in seconds: how long it was kept
//   record    its generation data, when it was made in the app (deleted only)
inline constexpr const char* kDeletionsFile = "deletions.jsonl";
// How long an image stays in the trash.
inline constexpr std::chrono::hours kTrashKept{24 * 30};

std::filesystem::path trashDir(const std::filesystem::path& outputDir);

struct Deleted {
    bool        ok      = false;
    bool        refused = false;   // not an image of the output folder: nothing was touched
    std::string error;             // why it could not be moved; "" when ok or refused
    std::string name;              // the image's file name
    std::string trashed;           // where it is now
    bool        recorded = false;  // the line was written (a deletion holds without it)
};

// Moves `file` to the trash and records it. Only a direct child of `outputDir`
// (isDirectChild): the gallery is a flat scan of that folder, so Delete never
// touches anything else. Never throws.
Deleted deleteImage(const std::filesystem::path& file, const std::filesystem::path& outputDir,
                    std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

// The last deletion of the record that was not taken back and whose file is
// still in the trash: what Undo restores. nullopt when there is none.
struct Trashed {
    std::string name;      // in the output folder
    std::string trashed;   // path in the trash
};
std::optional<Trashed> lastDeleted(const std::filesystem::path& outputDir);
// The same of the images of that name only.
std::optional<Trashed> lastDeleted(const std::filesystem::path& outputDir, const std::string& name);

// What can be restored, the last deleted first (scan()'s order): the images
// the record says were deleted and whose file is still there. A file put
// there by hand is not one of them. Never throws.
struct InTrash {
    ImageEntry  image;   // the file in the trash; `modified`: when it was deleted
    std::string name;    // the one it had in the output folder
};
std::vector<InTrash> inTrash(const std::filesystem::path& outputDir);

struct Restored {
    bool        ok = false;
    std::string path;    // the image, back in the output folder
    std::string error;   // why not: nothing to restore, the name is taken again, the move failed
};
// Undo: lastDeleted() back in the output folder under its name, with its own
// date (so its place in the gallery), and a "restored" line. An image of that
// name made meanwhile is never replaced. Never throws.
Restored restoreLastDeleted(const std::filesystem::path& outputDir,
                            std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

// That one back, whatever was deleted since; the same rules.
Restored restore(const Trashed& image, const std::filesystem::path& outputDir,
                 std::chrono::system_clock::time_point now = std::chrono::system_clock::now());

// Removes for good the images deleted more than `kept` ago, by the record's
// time. A file the record does not name (put there by hand) and the record
// itself stay. Returns how many were removed. Never throws.
int emptyTrash(const std::filesystem::path& outputDir,
               std::chrono::system_clock::time_point now = std::chrono::system_clock::now(),
               std::chrono::seconds kept = kTrashKept);

} // namespace gallery
