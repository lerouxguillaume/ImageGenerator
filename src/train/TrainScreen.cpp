#include "TrainScreen.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <system_error>

namespace fs = std::filesystem;

namespace train {

namespace {

// The folder as one comparable text: absolute, links followed as far as the
// path exists, no "." or "..", no separator at the end.
std::string folderKey(const fs::path& folder) {
    if (folder.empty()) return {};
    std::error_code ec;
    fs::path p = fs::weakly_canonical(folder, ec);
    if (ec) {
        p = fs::absolute(folder, ec);
        if (ec) p = folder;
    }
    p = p.lexically_normal();
    if (!p.has_filename() && p.has_parent_path() && p != p.root_path()) p = p.parent_path();
    std::string key = p.generic_string();
#ifdef _WIN32
    std::transform(key.begin(), key.end(), key.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
#endif
    return key;
}

std::string plural(std::size_t n, const char* one, const char* many) {
    return std::to_string(n) + " " + (n == 1 ? one : many);
}

} // namespace

bool sameFolder(const fs::path& a, const fs::path& b) {
    const std::string ka = folderKey(a);
    return !ka.empty() && ka == folderKey(b);
}

std::string openRefusal(const fs::path& folder, const fs::path& outputDir) {
    std::error_code ec;
    if (folder.empty() || !fs::is_directory(folder, ec))
        return "This folder is not there: " + folder.string();
    if (sameFolder(folder, outputDir))
        return "The output folder cannot be a dataset: a dataset is a folder made for it. "
               "Choose or make another folder.";
    return {};
}

std::vector<std::string> withRecent(std::vector<std::string> recent, const std::string& folder) {
    if (folder.empty()) return recent;
    std::erase_if(recent, [&](const std::string& r) { return sameFolder(r, folder); });
    recent.insert(recent.begin(), folder);
    if (recent.size() > kMaxRecentDatasets) recent.resize(kMaxRecentDatasets);
    return recent;
}

GridLayout gridLayout(float width, std::size_t count) {
    GridLayout l;
    l.columns = std::max(1, static_cast<int>(std::floor((width + kGridGap) / (kGridCell + kGridGap))));
    l.rows    = static_cast<int>((count + static_cast<std::size_t>(l.columns) - 1)
                                 / static_cast<std::size_t>(l.columns));
    l.height  = l.rows == 0 ? 0.f
              : static_cast<float>(l.rows) * (kGridCell + kGridLabel + kGridGap) - kGridGap;
    return l;
}

GridBox gridBox(const GridLayout& layout, std::size_t index) {
    const std::size_t columns = static_cast<std::size_t>(std::max(1, layout.columns));
    const std::size_t row     = index / columns;   // whole rows above it
    return {static_cast<float>(index % columns) * (kGridCell + kGridGap),
            static_cast<float>(row) * (kGridCell + kGridLabel + kGridGap),
            kGridCell, kGridCell + kGridLabel};
}

float gridMaxScroll(const GridLayout& layout, float viewHeight) {
    return std::max(0.f, layout.height - std::max(0.f, viewHeight));
}

GridRange gridVisible(const GridLayout& layout, std::size_t count, float scroll, float viewHeight) {
    if (count == 0 || viewHeight <= 0.f || layout.rows == 0) return {};
    const float       rowStep = kGridCell + kGridLabel + kGridGap;
    const std::size_t columns = static_cast<std::size_t>(std::max(1, layout.columns));
    const float       top     = std::max(0.f, scroll);
    // A row is in view while its box (without the gap under it) crosses the region.
    const std::size_t firstRow = static_cast<std::size_t>(
        std::max(0.f, std::floor((top - (rowStep - kGridGap)) / rowStep) + 1.f));
    const std::size_t endRow   = static_cast<std::size_t>(std::ceil((top + viewHeight) / rowStep));
    GridRange r;
    r.first = std::min(count, firstRow * columns);
    r.last  = std::min(count, endRow * columns);
    if (r.last < r.first) r.last = r.first;
    return r;
}

std::size_t gridCellAt(const GridLayout& layout, std::size_t count, float x, float y) {
    if (x < 0.f || y < 0.f || count == 0) return kNoCell;
    const float colStep = kGridCell + kGridGap;
    const float rowStep = kGridCell + kGridLabel + kGridGap;
    const std::size_t column = static_cast<std::size_t>(x / colStep);
    const std::size_t row    = static_cast<std::size_t>(y / rowStep);
    if (column >= static_cast<std::size_t>(std::max(1, layout.columns))) return kNoCell;
    if (x - static_cast<float>(column) * colStep >= kGridCell) return kNoCell;               // the gap beside
    if (y - static_cast<float>(row) * rowStep >= kGridCell + kGridLabel) return kNoCell;     // the gap under
    const std::size_t index = row * static_cast<std::size_t>(std::max(1, layout.columns)) + column;
    return index < count ? index : kNoCell;
}

GridBox gridTickBox(const GridBox& cell) {
    constexpr float side = 22.f, inset = 5.f;
    return {cell.x + cell.w - side - inset, cell.y + inset, side, side};
}

std::string tokensLine(int tokens) {
    std::string line = std::to_string(tokens) + " of " + std::to_string(kCaptionTokens) + " tokens";
    if (tokensOver(tokens)) line += ": the training reads the first " + std::to_string(kCaptionTokens);
    return line;
}

bool tokensOver(int tokens) { return tokens > kCaptionTokens; }

std::size_t nextWithoutCaption(const Dataset& dataset, std::size_t from) {
    const std::size_t n = dataset.images.size();
    for (std::size_t step = 1; step < n; ++step) {
        const std::size_t i = (from + step) % n;
        if (!dataset.images[i].hasCaption()) return i;
    }
    return kNoCell;
}

std::string lengthNote(const CheckReport& report) {
    if (report.images.empty() || report.steps <= 0) return "no image goes into the training";
    const long seen = std::max(1L, std::lround(report.seenTimes));
    return "each image is seen about " + std::to_string(seen) + (seen == 1 ? " time, " : " times, ")
         + report.timeText + ", " + plural(static_cast<std::size_t>(report.files), "file", "files");
}

std::string usedLine(const CheckReport& report, std::size_t datasetImages) {
    return std::to_string(report.images.size()) + " of " + plural(datasetImages, "image goes", "images go")
         + " into the training";
}

std::string runTimeText(double elapsedSeconds, double trainingSeconds, int step, int total) {
    // aboutDuration says "about 4 min": the word is kept for what is left only.
    const auto plain = [](double seconds) {
        const std::string text = aboutDuration(seconds);
        return text.starts_with("about ") ? text.substr(6) : text;
    };
    std::string text = plain(std::max(0.0, elapsedSeconds)) + " so far";
    if (step > 0 && total > step && trainingSeconds > 0.0)
        text += ", " + aboutDuration(trainingSeconds / step * (total - step)) + " left";
    return text;
}

std::string countsLine(const Dataset& dataset) {
    const std::size_t total = dataset.images.size();
    if (total == 0) return "No image in this folder (.png, .jpg, .jpeg, .webp)";
    const std::size_t without = dataset.withoutCaption();
    std::size_t takenOut = 0;
    for (const DatasetImage& image : dataset.images)
        if (image.hasCaption() && image.leftOut) ++takenOut;
    std::string line = plural(total, "image", "images") + ": " + std::to_string(dataset.usedCount()) + " used";
    if (without > 0) line += ", " + std::to_string(without) + " without a caption (not used)";
    if (takenOut > 0) line += ", " + std::to_string(takenOut) + " taken out";
    return line;
}

} // namespace train
