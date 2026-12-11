#pragma once
#include <filesystem>
#include <string>

namespace gallery {

// The thumbnail of `image` in `cacheDir` (ThumbCache.hpp), made when it is not
// there or is another image's: the file decoded in full, brought to fit
// kThumbSide (never enlarged, its transparency kept), written as a small PNG
// with the image's date. Returns its path; "" when the image cannot be read or
// the thumbnail cannot be written (the caller then decodes the image itself).
// Decodes a whole file on a miss: run it on a worker thread. Several threads
// may call it for different images. Never throws.
std::string ensureThumb(const std::filesystem::path& image, const std::filesystem::path& cacheDir);

} // namespace gallery
