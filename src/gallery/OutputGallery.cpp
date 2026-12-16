#include "../platform/ExecutablePath.hpp"
#include "OutputGallery.hpp"

#include <algorithm>
#include <cctype>
#include <system_error>

namespace gallery {

// Equal times happen (a batch on a share whose clock counts by 2 s): the
// name decides then, so the order is the same at every scan. Descending,
// like the times: `_2` of a batch is before `_1`.
bool listedBefore(const ImageEntry& a, const ImageEntry& b) {
    if (a.modified != b.modified) return a.modified > b.modified;
    return a.filename > b.filename;
}

std::vector<ImageEntry> scan(const std::filesystem::path& dir) {
    std::vector<ImageEntry> entries;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        // In any case: a camera or another tool writes PHOTO.JPG.
        std::string ext = entry.path().extension().string();
        for (char& c : ext) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg") continue;
        std::error_code tec;
        entries.push_back({
            entry.path().string(),
            entry.path().filename().string(),
            std::filesystem::last_write_time(entry.path(), tec)
        });
    }
    std::sort(entries.begin(), entries.end(), listedBefore);
    return entries;
}

std::string outputFileName(std::int64_t ticks) {
    return "img_" + std::to_string(ticks) + ".png";
}

std::string batchImagePath(const std::string& basePath, int index, int total) {
    if (total <= 1) return basePath;
    const auto dot = basePath.rfind('.');
    const std::string idx = std::to_string(index);
    // Only a dot in the file name is an extension, not one in a directory name.
    const auto sep = basePath.find_last_of("/\\");
    if (dot == std::string::npos || (sep != std::string::npos && dot < sep))
        return basePath + "_" + idx;
    return basePath.substr(0, dot) + "_" + idx + basePath.substr(dot);
}

std::string lastWrittenBatchImage(const std::string& basePath, int total) {
    for (int index = std::max(total, 1); index >= 1; --index) {
        const std::string path = batchImagePath(basePath, index, total);
        std::error_code ec;
        if (std::filesystem::is_regular_file(std::filesystem::path(path), ec)) return path;
    }
    return {};
}

std::string absoluteOutputDir(const std::string& configured, const std::filesystem::path& base) {
    return platform::absoluteFrom(configured, base);   // the rule of every path of the app
}

std::string outputDirProblem(const std::string& configured, const std::filesystem::path& base) {
    const std::string dir = absoluteOutputDir(configured, base);
    std::error_code ec;
    if (!dir.empty()) std::filesystem::create_directories(dir, ec);
    if (configured.empty() || !std::filesystem::is_directory(dir, ec))
        return "Output directory is not usable: '" + configured + "' \xe2\x80\x94 fix it in Settings.";
    return {};
}

bool isDirectChild(const std::filesystem::path& file, const std::filesystem::path& dir) {
    if (file.empty() || dir.empty()) return false;
    std::error_code ec;
    const auto canonDir  = std::filesystem::weakly_canonical(dir, ec);
    if (ec) return false;
    const auto canonFile = std::filesystem::weakly_canonical(file, ec);
    if (ec) return false;
    return canonFile != canonDir && canonFile.parent_path() == canonDir;
}

int moveSelection(int index, int count, int cols, Step step) {
    if (count <= 0) return -1;
    if (index < 0 || index >= count)
        return step == Step::Next || step == Step::First ? 0 : -1;
    switch (step) {
        case Step::Previous: return std::max(index - 1, 0);
        case Step::Next:     return std::min(index + 1, count - 1);
        case Step::First:    return 0;
        case Step::Last:     return count - 1;
        case Step::RowUp:    return cols > 0 && index - cols >= 0 ? index - cols : index;
        case Step::RowDown:
            if (cols <= 0) return index;
            if (index + cols < count) return index + cols;
            return index / cols < (count - 1) / cols ? count - 1 : index;
    }
    return index;
}

} // namespace gallery
