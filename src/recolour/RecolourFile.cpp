#include "RecolourFile.hpp"
#include "../failure/Failure.hpp"

#include "Recolour.hpp"
#include "../gallery/ImageFile.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/RecordNote.hpp"
#include "../inpaint/InpaintMask.hpp"
#include "../managers/Logger.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>

namespace recolour {

namespace {

// Read through a stream + imdecode, as the pipeline writes through imencode +
// a stream: the same path handling on both sides.
std::vector<uchar> bytesOf(const std::string& path) {
    std::vector<uchar> bytes;
    std::ifstream in(path, std::ios::binary);
    if (in) bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return bytes;
}

} // namespace

void recolourFile(const Request& request, failure::Notes* notes) {
    const std::vector<uchar> bytes = bytesOf(request.sourcePath);
    cv::Mat image = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty()) throw failure::Error(failure::input("Could not read the image to recolour: " + request.sourcePath));
    if (!image.isContinuous()) image = image.clone();

    cv::Mat maskImage;
    if (!request.maskPath.empty()) {
        const std::vector<uchar> maskBytes = bytesOf(request.maskPath);
        maskImage = maskBytes.empty() ? cv::Mat() : cv::imdecode(maskBytes, cv::IMREAD_GRAYSCALE);
        if (maskImage.empty()) throw failure::Error(failure::input("Could not read the mask: " + request.maskPath));
    } else if (!request.maskGrey.empty()
               && request.maskGrey.size() == static_cast<std::size_t>(request.maskW) * request.maskH) {
        maskImage = cv::Mat(request.maskH, request.maskW, CV_8UC1,
                            const_cast<std::uint8_t*>(request.maskGrey.data())).clone();
    } else {
        throw failure::Error(failure::input("Recolour needs a painted area (a mask)"));
    }
    cv::Mat maskResized;
    cv::resize(maskImage, maskResized, {image.cols, image.rows}, 0, 0, cv::INTER_LINEAR);
    if (!maskResized.isContinuous()) maskResized = maskResized.clone();

    const auto painted = inpaint::fromGrey(maskResized.data, image.cols, image.rows);
    if (inpaint::isEmpty(painted)) throw failure::Error(failure::input("Nothing is painted: there is no area to recolour"));
    const int radius = inpaint::featherRadiusFor(image.cols, image.rows, request.feather);
    apply(image.data, inpaint::feather(painted, image.cols, image.rows, radius), image.cols, image.rows,
          image.channels(), request.colour);

    std::vector<uchar> png;
    if (!cv::imencode(".png", image, png))
        throw std::runtime_error("Could not encode the recoloured image as PNG: " + request.outputPath);

    // The source's generation data, plus what was done here. Never a reason to
    // lose the image.
    try {
        const auto json = gallery::readPngText(bytes, gallery::kRecordKeyword);
        if (auto record = json ? gallery::recordFromJson(*json) : std::nullopt) {
            record->recolour.enabled = true;
            record->recolour.source  = std::filesystem::path(request.sourcePath).filename().string();
            record->recolour.colour  = inpaint::hexOfColour(request.colour);
            if (!gallery::embedRecord(png, *record))
                gallery::recordNotWritten(request.outputPath, gallery::kUnexpectedPngLayout, notes);
        }
    } catch (const std::exception& e) {
        gallery::recordNotWritten(request.outputPath, e.what(), notes);
    }

    gallery::writeImageFile(request.outputPath, png.data(), png.size()).orThrow();
    Logger::info("Recoloured image saved: " + request.outputPath + " (#" + inpaint::hexOfColour(request.colour)
                 + ", soft edge " + std::to_string(radius) + " px)");
}

} // namespace recolour
