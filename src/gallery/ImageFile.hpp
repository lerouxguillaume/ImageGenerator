#pragma once
// Writing a finished image file: the bytes go to `<path>.tmp`, which then takes
// the final name. A full disk or a crash in the middle leaves no half-written
// `img_*.png` for the gallery to list (the scan knows `.png` / `.jpg` only).
#include "../failure/Failure.hpp"

#include <cstddef>
#include <filesystem>

namespace gallery {

// An Input failure when the file cannot be written or renamed; the temporary
// file is removed and what was at `path` before is left as it was. The folder
// must exist.
failure::Result<void> writeImageFile(const std::filesystem::path& path, const unsigned char* data, std::size_t size);

// The temporary name used for `path`.
std::filesystem::path temporaryImagePath(const std::filesystem::path& path);

} // namespace gallery
