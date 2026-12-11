#include "ContactSheet.hpp"
#include "../failure/Failure.hpp"

#include "../gallery/ImageFile.hpp"
#include "../gallery/ImageMetadata.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <stdexcept>

namespace sheet {

namespace {

// The label of an image, fitted to the width: when it is too long the name
// loses its beginning ("...8166_2  seed 42"), since the end of a name is what
// tells two images of a batch apart and the seed is what is looked for. The
// drawing font knows ASCII only: any other byte becomes '?'.
std::string fitted(const std::string& fileName, std::optional<std::int64_t> seed,
                   int width, double scale, int thickness) {
    auto ascii = [](std::string text) {
        for (char& c : text)
            if (static_cast<unsigned char>(c) < 0x20 || static_cast<unsigned char>(c) > 0x7E) c = '?';
        return text;
    };
    auto wide = [&](const std::string& s) {
        int baseline = 0;
        return cv::getTextSize(s, cv::FONT_HERSHEY_SIMPLEX, scale, thickness, &baseline).width > width;
    };
    std::string whole = ascii(label(fileName, seed));
    if (!wide(whole)) return whole;
    const std::string name = ascii(label(fileName, std::nullopt));
    const std::string rest = whole.substr(name.size());   // "  seed N", or nothing
    for (std::size_t cut = 1; cut < name.size(); ++cut) {
        std::string shorter = "..." + name.substr(cut) + rest;
        if (!wide(shorter)) return shorter;
    }
    return "..." + rest;
}

} // namespace

void writeSheet(const std::vector<std::string>& paths, const std::string& outputPath, int cell) {
    const int count = static_cast<int>(paths.size());
    if (count < 2) throw failure::Error(failure::input("A contact sheet needs at least two images"));
    if (count > kMaxImages)
        throw failure::Error(failure::input("A contact sheet takes at most " + std::to_string(kMaxImages) + " images"));

    const Layout l = layout(count, cell);
    cv::Mat canvas(l.height, l.width, CV_8UC3, cv::Scalar(24, 24, 24));
    const double fontScale = l.labelHeight / 44.0;
    const int    thickness = l.labelHeight >= 48 ? 2 : 1;

    for (int i = 0; i < count; ++i) {
        const std::string& path = paths[static_cast<std::size_t>(i)];
        // Read through a stream + imdecode, as the pipeline writes: the same
        // path handling on both sides.
        std::vector<uchar> bytes;
        {
            std::ifstream in(path, std::ios::binary);
            if (in) bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        const cv::Mat image = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_COLOR);
        if (image.empty()) throw failure::Error(failure::input("Could not read an image of the contact sheet: " + path));

        const Rect place = fit(imageBox(l, i), image.cols, image.rows);
        cv::Mat scaled;
        cv::resize(image, scaled, {place.w, place.h}, 0, 0,
                   place.w < image.cols ? cv::INTER_AREA : cv::INTER_CUBIC);
        scaled.copyTo(canvas(cv::Rect(place.x, place.y, place.w, place.h)));

        // The seed, when the file carries its generation data.
        std::optional<std::int64_t> seed;
        try {
            const auto json = gallery::readPngText(bytes, gallery::kRecordKeyword);
            if (const auto record = json ? gallery::recordFromJson(*json) : std::nullopt) seed = record->seed;
        } catch (const std::exception&) {   // NOLINT(bugprone-empty-catch): no data, or data this build cannot read: the name alone
        }
        const Rect strip = labelBox(l, i);
        const std::string text =
            fitted(std::filesystem::path(path).filename().string(), seed, strip.w, fontScale, thickness);
        int baseline = 0;
        const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseline);
        cv::putText(canvas, text, {strip.x, strip.y + (strip.h + size.height) / 2}, cv::FONT_HERSHEY_SIMPLEX,
                    fontScale, cv::Scalar(210, 210, 210), thickness, cv::LINE_AA);
    }

    std::vector<uchar> png;
    if (!cv::imencode(".png", canvas, png))
        throw std::runtime_error("Could not encode the contact sheet as PNG: " + outputPath);
    gallery::writeImageFile(outputPath, png.data(), png.size()).orThrow();
}

} // namespace sheet
