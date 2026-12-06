#pragma once
#include <filesystem>

namespace platform {

// The folder of the running executable: where config.json, models/, scripts/
// and detectors/ are looked for. Asked from the OS once; the working directory
// when the OS cannot say. The one place that asks: main, the controllers and
// sd::resourceDir() all go through it.
const std::filesystem::path& executableDir();

// A path of the app (config.json, presets.json, a folder of the settings) as an
// absolute one: `configured` as it is when it is absolute, else taken from
// `base`. Empty stays empty. Forward slashes.
std::string absoluteFrom(const std::string& configured, const std::filesystem::path& base);

// The same from the executable's folder. Every file or folder the app opens by
// a relative name goes through here, never through the working directory: on
// Windows an open file dialog moves the working directory of the whole process
// until it closes, and the app goes on running meanwhile (QA pass 16, L1).
std::string appPath(const std::string& configured);

} // namespace platform
