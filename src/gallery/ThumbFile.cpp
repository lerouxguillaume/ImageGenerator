#include "ThumbFile.hpp"

#include "ThumbCache.hpp"
#include "../platform/AtomicFile.hpp"

#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <exception>
#include <fstream>
#include <iterator>
#include <string_view>
#include <vector>

namespace gallery {

std::string ensureThumb(const std::filesystem::path& image, const std::filesystem::path& cacheDir) {
    try {
        const std::filesystem::path thumb = thumbPath(cacheDir, image);
        if (thumbFresh(thumb, image)) return thumb.string();

        // Read through a stream + imdecode, as the pipeline writes through
        // imencode: cv::imread does not take a path with accents on Windows.
        std::vector<unsigned char> bytes;
        {
            std::ifstream in(image, std::ios::binary);
            if (in) bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
        }
        // A JPEG upright, as the window shows it and a run reads it: UNCHANGED,
        // which a PNG needs for its transparency, leaves a photo on its side.
        const bool jpeg = bytes.size() > 2 && bytes[0] == 0xFF && bytes[1] == 0xD8;
        cv::Mat src = bytes.empty() ? cv::Mat()
                                    : cv::imdecode(bytes, jpeg ? cv::IMREAD_COLOR : cv::IMREAD_UNCHANGED);
        if (src.empty()) return {};
        if (src.depth() == CV_16U) src.convertTo(src, CV_8U, 1.0 / 257.0);
        else if (src.depth() != CV_8U) return {};

        const double scale = std::min(1.0, static_cast<double>(kThumbSide) / std::max(src.cols, src.rows));
        cv::Mat small = src;
        if (scale < 1.0)
            cv::resize(src, small, {std::max(1, static_cast<int>(src.cols * scale)),
                                    std::max(1, static_cast<int>(src.rows * scale))}, 0, 0, cv::INTER_AREA);
        std::vector<unsigned char> png;
        // The lightest compression: the file is small either way, and it is
        // written while the gallery waits for it.
        if (!cv::imencode(".png", small, png, {cv::IMWRITE_PNG_COMPRESSION, 1})) return {};
        if (!platform::writeFileAtomic(
                thumb, std::string_view(reinterpret_cast<const char*>(png.data()), png.size())))
            return {};
        if (!stampThumb(thumb, image)) return {};
        return thumb.string();
    } catch (const std::exception&) {
        // An image OpenCV cannot read, or a cache folder that cannot be
        // written: no thumbnail for it.
        return {};
    }
}

} // namespace gallery
