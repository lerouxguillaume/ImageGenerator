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

std::string datasetName(const std::string& folder) {
    fs::path p(folder);
    if (!p.has_filename()) p = p.parent_path();   // "a/b/": the name is "b"
    const std::u8string name = p.filename().u8string();
    return {name.begin(), name.end()};
}

fs::path newDatasetRoot(const std::vector<std::string>& recent) {
    if (recent.empty()) return {};
    fs::path p(recent.front());
    if (!p.has_filename()) p = p.parent_path();
    return p.parent_path();
}

std::string datasetNameRefusal(std::string_view name) {
    if (name.empty()) return "Type a name for the dataset.";
    if (!validDatasetName(name))
        return "A folder cannot be named so: no / \\ : * ? \" < > |, and no dot or space at its ends.";
    return {};
}

std::string newDatasetRefusal(const fs::path& root, std::string_view name) {
    if (std::string why = datasetNameRefusal(name); !why.empty()) return why;
    std::error_code ec;
    if (root.empty() || !fs::is_directory(root, ec)) return "There is no folder at " + root.string() + " to make it in.";
    const fs::path folder = root / fs::path(std::u8string(name.begin(), name.end()));
    if (fs::exists(folder, ec)) return "There is already a folder named so in " + root.string() + ".";
    return {};
}

ImageMark markOf(const DatasetImage& image) {
    if (!image.hasCaption()) return ImageMark::NoCaption;
    return image.leftOut ? ImageMark::LeftOut : ImageMark::Used;
}

std::string captionLine(const DatasetImage& image) {
    return image.hasCaption() ? image.caption : "Needs a caption";
}

std::string addedLine(std::size_t added, int failed, const std::string& firstError, const std::string& dataset) {
    if (added == 0 && failed <= 0) return {};
    std::string line = plural(added, "image", "images") + " added to " + dataset;
    if (failed > 0) line += "; " + std::to_string(failed) + " not copied: " + firstError;
    return line;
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
