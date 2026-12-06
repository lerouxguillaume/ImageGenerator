#pragma once
#include <filesystem>

namespace platform {

// The folder of the running executable: where config.json, models/, scripts/
// and detectors/ are looked for. Asked from the OS once; the working directory
// when the OS cannot say. The one place that asks: main, the controllers and
// sd::resourceDir() all go through it.
const std::filesystem::path& executableDir();

} // namespace platform
