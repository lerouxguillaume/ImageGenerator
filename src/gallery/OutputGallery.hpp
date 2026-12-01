#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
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

// Images (.png / .jpg / .jpeg, regular files) directly inside `dir`, newest
// first. Not recursive. A missing or unreadable directory gives an empty list.
std::vector<ImageEntry> scan(const std::filesystem::path& dir);

// File name of a generation started at `ticks` (system_clock ticks since epoch):
// "img_<ticks>.png".
std::string outputFileName(std::int64_t ticks);

// Path of image `index` (1-based) of a run of `total` images whose requested
// output path is `basePath`. A single-image run writes `basePath` itself; a
// batch writes "<stem>_<index><ext>" for EVERY image, the first included.
std::string batchImagePath(const std::string& basePath, int index, int total);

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

// Path to select once the item at `index` is deleted: the previous (newer) item
// if there is one, else the next, else "".
template <class Items>
std::string neighbourPath(const Items& items, int index) {
    const int n = static_cast<int>(items.size());
    if (index > 0 && index - 1 < n) return items[static_cast<std::size_t>(index - 1)].path;
    if (index >= 0 && index + 1 < n) return items[static_cast<std::size_t>(index + 1)].path;
    return {};
}

} // namespace gallery
