#include "OutputGallery.hpp"

#include <algorithm>
#include <system_error>

namespace gallery {

std::vector<ImageEntry> scan(const std::filesystem::path& dir) {
    std::vector<ImageEntry> entries;
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        const std::string ext = entry.path().extension().string();
        if (ext != ".png" && ext != ".jpg" && ext != ".jpeg") continue;
        std::error_code tec;
        entries.push_back({
            entry.path().string(),
            entry.path().filename().string(),
            std::filesystem::last_write_time(entry.path(), tec)
        });
    }
    std::sort(entries.begin(), entries.end(), [](const auto& a, const auto& b) {
        return a.modified > b.modified;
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
