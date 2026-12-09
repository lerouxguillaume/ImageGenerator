#pragma once
#include <cstdint>
#include <filesystem>
#include <string_view>

// What the checks before a training need to know of an image file, read
// without decoding it: its size in pixels, from the file's header, and a hash
// of its bytes (two files with the same bytes are the same image twice). No
// OpenCV: covered by domain_tests.
namespace train {

struct ImageSize {
    int width  = 0;
    int height = 0;
    bool known() const { return width > 0 && height > 0; }
    bool operator==(const ImageSize&) const = default;
};

// The size a PNG, JPEG or WebP file says it has, from its first bytes. Not
// known (0 x 0) when the bytes are none of the three or stop too early. The
// orientation a camera writes in a JPEG is not applied: the trainer does not
// apply it either.
ImageSize imageSizeFromHeader(std::string_view bytes);

struct ImageFacts {
    ImageSize      size;
    std::uintmax_t bytes = 0;   // the file's length; 0: it could not be read
    std::uint64_t  hash  = 0;   // FNV-1a of its bytes
    bool sameFileAs(const ImageFacts& o) const { return bytes > 0 && bytes == o.bytes && hash == o.hash; }
};

// Reads the file once. A file that cannot be opened gives no size and no bytes.
ImageFacts readImageFacts(const std::filesystem::path& file);

} // namespace train
