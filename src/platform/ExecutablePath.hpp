#pragma once
#include <filesystem>

namespace platform {

// The folder of the running executable: where config.json, models/, scripts/
// and detectors/ are looked for. Asked from the OS once; the working directory
// when the OS cannot say. The one place that asks: main, the controllers and
// sd::resourceDir() all go through it.
const std::filesystem::path& executableDir();

// Where the app keeps what must be on a local disk: the Python environment of
// the import and its setup log. On Windows %LOCALAPPDATA%\ImageGenerator: the
// app may run from a shared or network folder, where a venv cannot be made (no
// symlinks). Elsewhere, and on Windows without that variable, executableDir().
std::filesystem::path localDataDir();

// A path with the system's separators (backslashes on Windows, where one typed
// with forward slashes, or made from a name of the settings, came out mixed in
// every line that printed it: "C:/app/controlnets\name", QA pass 35b). The two
// doors a path enters the app through call it, absoluteFrom() for the settings
// and withAbsolutePaths() for a command line, so that nothing that prints a
// path has to. Nothing else of the path changes; empty stays empty.
std::string systemPath(const std::string& path);

// A path of the app (config.json, presets.json, a folder of the settings) as an
// absolute one: `configured` when it is absolute, else taken from `base`; with
// the system's separators (systemPath). Empty stays empty.
std::string absoluteFrom(const std::string& configured, const std::filesystem::path& base);

// The same from the executable's folder. Every file or folder the app opens by
// a relative name goes through here, never through the working directory: on
// Windows an open file dialog moves the working directory of the whole process
// until it closes, and the app goes on running meanwhile (QA pass 16, L1).
std::string appPath(const std::string& configured);

// Where a folder chooser opens for a folder field of the settings: the field's
// folder as an absolute path (from `base` when relative), or the nearest folder
// above it that exists when it does not; with the separators of the system
// (the Windows chooser selects nothing for "loras" or a path with '/': QA pass
// 17 saw it open at the root of the tree). Empty stays empty.
std::string dialogStartFolder(const std::string& configured, const std::filesystem::path& base);

} // namespace platform
