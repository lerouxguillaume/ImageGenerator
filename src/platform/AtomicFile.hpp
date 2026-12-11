#pragma once
// Writing a whole file so that a crash or a full disk in the middle never
// leaves it empty or cut: the bytes go to `<path>.tmp`, which then takes the
// final name. Used by the image files, the import's fingerprint, the Python
// environment's wanted state and the training's image list (audit C3). The
// JSON files have their own (JsonFileIO::atomicWrite: it keeps a `.bak`).
#include <filesystem>
#include <string_view>

namespace platform {

// The temporary name used for `path`.
std::filesystem::path temporaryPath(const std::filesystem::path& path);

// False when the file cannot be written or renamed: the temporary file is
// removed and what was at `path` before is left as it was. The folder must
// exist.
[[nodiscard]] bool writeFileAtomic(const std::filesystem::path& path, std::string_view bytes);

} // namespace platform
