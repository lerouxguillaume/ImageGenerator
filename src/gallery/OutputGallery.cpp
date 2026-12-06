#include "OutputGallery.hpp"

#include <algorithm>
#include <cctype>
#include <system_error>

namespace gallery {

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
    // Equal times happen (a batch on a share whose clock counts by 2 s): the
    // name decides then, so the order is the same at every scan. Descending,
    // like the times: `_2` of a batch is before `_1`.
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        if (a.modified != b.modified) return a.modified > b.modified;
        return a.filename > b.filename;
    });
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

std::string absoluteOutputDir(const std::string& configured, const std::filesystem::path& base) {
    if (configured.empty()) return {};
    const std::filesystem::path dir(configured);
    if (dir.is_absolute()) return configured;
    return (base / dir).lexically_normal().generic_string();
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

} // namespace gallery
