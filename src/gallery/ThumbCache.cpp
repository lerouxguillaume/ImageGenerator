#include "ThumbCache.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <set>
#include <system_error>

namespace gallery {

namespace fs = std::filesystem;

fs::path thumbCacheDir(const fs::path& dataDir, const fs::path& outputDir) {
    std::error_code ec;
    fs::path folder = fs::weakly_canonical(outputDir, ec);
    if (ec) folder = outputDir;
    // One spelling: no ".." left, no separator at the end.
    folder = folder.lexically_normal();
    if (!folder.has_filename()) folder = folder.parent_path();
    // FNV-1a, 64 bits: the same digits at every start, which std::hash does
    // not promise.
    std::uint64_t h = 14695981039346656037ull;
    for (const char c : folder.generic_string()) {
        h ^= static_cast<unsigned char>(c);
        h *= 1099511628211ull;
    }
    char digits[17];
    std::snprintf(digits, sizeof digits, "%016llx", static_cast<unsigned long long>(h));
    return dataDir / "thumbs" / digits;
}

fs::path thumbPath(const fs::path& cacheDir, const fs::path& image) {
    return cacheDir / (image.filename().string() + ".png");
}

bool thumbFresh(const fs::path& thumb, const fs::path& image) {
    std::error_code ec;
    if (!fs::is_regular_file(thumb, ec)) return false;
    const auto made = fs::last_write_time(thumb, ec);
    if (ec) return false;
    const auto from = fs::last_write_time(image, ec);
    if (ec) return false;
    // Not to the tick: the cache may be on a disk that keeps dates less finely
    // than the output folder's (2 s on FAT), and it would never be fresh.
    const auto apart = made > from ? made - from : from - made;
    return apart < std::chrono::seconds(2);
}

bool stampThumb(const fs::path& thumb, const fs::path& image) {
    std::error_code ec;
    const auto from = fs::last_write_time(image, ec);
    if (ec) return false;
    fs::last_write_time(thumb, from, ec);
    return !ec;
}

int pruneThumbs(const fs::path& cacheDir, const std::vector<ImageEntry>& images) {
    std::set<std::string> wanted;
    for (const ImageEntry& image : images) wanted.insert(image.filename + ".png");
    int removed = 0;
    std::error_code ec;
    for (const auto& entry : fs::directory_iterator(cacheDir, ec)) {
        std::error_code fec;
        if (!entry.is_regular_file(fec)) continue;
        if (wanted.count(entry.path().filename().string())) continue;
        if (fs::remove(entry.path(), fec) && !fec) ++removed;
    }
    return removed;
}

} // namespace gallery
