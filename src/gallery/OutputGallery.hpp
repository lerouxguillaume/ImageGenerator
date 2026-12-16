#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// Headless rules for the output directory / gallery: file naming, the
// newest-first scan, selection after a refresh or a delete, and the delete
// guard. No SFML and no app state, so domain_tests covers it directly; the
// controller and the pipeline only call into here.
namespace gallery {

struct ImageEntry {
    std::string path;
    std::string filename;
    std::filesystem::file_time_type modified;
};

// The order of scan(): newest first; files of the same time by name,
// descending.
bool listedBefore(const ImageEntry& a, const ImageEntry& b);

// Images (.png / .jpg / .jpeg in any case, regular files) directly inside
// `dir`, in the order of listedBefore. Not
// recursive. A missing or unreadable directory gives an empty list.
std::vector<ImageEntry> scan(const std::filesystem::path& dir);

// The output directory as an absolute path: `configured` as it is when it is
// absolute, else taken from `base` (the executable's folder), never from the
// working directory. On Windows an open file dialog moves the working directory
// of the whole process until it closes; an image that ended meanwhile was not
// written (QA pass 16, L1). An empty `configured` stays empty.
std::string absoluteOutputDir(const std::string& configured, const std::filesystem::path& base);

// Before a job writes into the output directory: it is created when missing.
// Returns what is wrong for the user (the folder as typed, and where to fix
// it), or "" when the folder is there. An empty setting is never usable.
std::string outputDirProblem(const std::string& configured, const std::filesystem::path& base);

// File name of a generation started at `ticks` (system_clock ticks since epoch):
// "img_<ticks>.png".
std::string outputFileName(std::int64_t ticks);

// Path of image `index` (1-based) of a run of `total` images whose requested
// output path is `basePath`. A single-image run writes `basePath` itself; a
// batch writes "<stem>_<index><ext>" for EVERY image, the first included.
std::string batchImagePath(const std::string& basePath, int index, int total);

// The last image of that run that is on disk, for a run that was cancelled or
// that failed after some of its images: the one with the highest index.
// Empty when it wrote none.
std::string lastWrittenBatchImage(const std::string& basePath, int total);

// True when `file` sits directly inside `dir` (after resolving "." / ".." and
// symlinks where they exist). The gallery is a flat scan of the output
// directory, so Delete must never touch anything else.
bool isDirectChild(const std::filesystem::path& file, const std::filesystem::path& dir);

// Index of the item whose `.path` equals `target`; otherwise 0 (the newest), or
// -1 for an empty gallery.
template <class Items>
int findSelection(const Items& items, const std::string& target) {
    for (int i = 0; i < static_cast<int>(items.size()); ++i)
        if (items[static_cast<std::size_t>(i)].path == target) return i;
    return items.empty() ? -1 : 0;
}

// The selection once the folder has been read again. `target` is the image to
// come back on (the one shown, or the one a run just made); "" = nothing was
// selected. Nothing selected stays so (-1): a file that lands in the folder
// from outside does not take the view (QA pass 17; decided 2026-12-08), nor
// does a change of model. The first read of a folder (`firstLoad`: the app's
// start, another output folder) shows its newest image. A target that is no
// longer there falls to the newest, as in findSelection.
template <class Items>
int selectionAfterRefresh(const Items& items, const std::string& target, bool firstLoad) {
    if (target.empty() && !firstLoad) return -1;
    return findSelection(items, target);
}

// Path to select once the item at `index` is deleted: the previous (newer) item
// if there is one, else the next, else "".
template <class Items>
std::string neighbourPath(const Items& items, int index) {
    const int n = static_cast<int>(items.size());
    if (index > 0 && index - 1 < n) return items[static_cast<std::size_t>(index - 1)].path;
    if (index >= 0 && index + 1 < n) return items[static_cast<std::size_t>(index) + 1].path;
    return {};
}

// A key of the gallery: where the selection goes from `index` (-1 = nothing
// selected) among `count` images. `cols` is the number of images in a row of
// the grid, 0 in the strip, where RowUp and RowDown move nothing. The ends do
// not wrap. RowDown from the row before the last, under which there is no
// image, goes to the last image. With nothing selected Next and First select
// the newest (index 0) and the others select nothing.
enum class Step : std::uint8_t { Previous, Next, RowUp, RowDown, First, Last };
int moveSelection(int index, int count, int cols, Step step);

// After a rescan: give each item of `fresh` the thumbnail its file already had
// in `old` (same path AND same modification time), and return the indices of the
// `fresh` items that still have none, in order. A refresh then decodes only the
// new or changed files instead of the whole directory.
// Items need `.path`, `.modified` and a pointer-like `.thumbnail`.
template <class Items>
std::vector<std::size_t> carryOverThumbnails(Items& old, Items& fresh) {
    std::unordered_map<std::string, std::size_t> byPath;
    byPath.reserve(old.size());
    for (std::size_t i = 0; i < old.size(); ++i) byPath.emplace(old[i].path, i);

    std::vector<std::size_t> missing;
    for (std::size_t i = 0; i < fresh.size(); ++i) {
        const auto it = byPath.find(fresh[i].path);
        if (it != byPath.end() && old[it->second].thumbnail
            && old[it->second].modified == fresh[i].modified)
            fresh[i].thumbnail = std::move(old[it->second].thumbnail);
        if (!fresh[i].thumbnail) missing.push_back(i);
    }
    return missing;
}

} // namespace gallery
