#pragma once
#include "HeadlessArgs.hpp"
#include "../config/AppConfig.hpp"
#include "../presets/PresetManager.hpp"
#include "../controlnet/ControlNetCatalog.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../platform/ExecutablePath.hpp"

#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>

// What a command takes from the app's settings (config.json), and how a
// command line names a thing of the app's lists. Covered by domain_tests.
//
// The order is the same for everything: a flag wins over the settings, the
// settings win over the built-in value. A command is the window without the
// window: it finds the LoRAs, the upscalers, the ControlNets and the detectors
// where Settings says, and starts from the steps and the CFG scale of the
// model as the window does (QA pass 33: a command that looked in the built-in
// folders did not know what the window had been told). --no-config is for a
// run that must not depend on anybody's file: the golden harness.
//
// A thing of a list is named in one of two ways, never guessed between:
//   --lora NAME          a file of the LoRA folder       --lora-file FILE
//   --controlnet NAME    a folder of the ControlNet one  --controlnet-dir DIR
//   --model ID           a model of the list             --model-dir DIR
// and the folder of a whole list has a plural flag (--loras-dir,
// --upscalers-dir, --controlnets-dir, --detectors-dir).
namespace headless {

struct Settings {
    std::filesystem::path file;           // the file looked for; empty with --no-config
    bool                  read = false;   // false: the built-in values
    AppConfig             config;
};

// The settings of a run: the app's config.json, the file --config names, or
// with --no-config the built-in values. The app's own file missing is a first
// start (the built-in values); a file that is named and is not there, or any
// file that cannot be read, stops the run. Nothing is written to it.
inline Settings readSettings(int argc, char** argv) {
    namespace fs = std::filesystem;
    requireAtMostOnce(argc, argv, "--config", "a run has one settings file");
    const char* named = argValue(argc, argv, "--config");
    Settings s;
    if (hasFlag(argc, argv, "--no-config")) {
        if (named) throw std::invalid_argument("--config and --no-config: give one of them");
        return s;
    }
    if (named && !*named) throw std::invalid_argument("--config: no file named");
    s.file = named ? fs::absolute(named) : fs::path(platform::appPath("config.json"));
    std::error_code ec;
    if (!fs::exists(s.file, ec)) {
        if (named) throw std::invalid_argument("--config: no such file: " + s.file.string());
        return s;
    }
    std::optional<AppConfig> read = AppConfig::read(s.file.string());
    if (!read)
        throw std::invalid_argument("the settings cannot be read (not a JSON object): " + s.file.string());
    s.config = std::move(*read);
    s.read   = true;
    return s;
}

// A path as a command prints it: in the system's own form (backslashes on
// Windows, where a path built from the app's folder has forward slashes), so
// that every path of an output reads the same and can be pasted back.
inline std::string shownPath(std::filesystem::path path) { return path.make_preferred().string(); }

// What a command prints first: which settings it runs with.
inline std::string settingsLine(const Settings& s) {
    if (s.file.empty()) return "Settings: none (--no-config), the built-in values";
    return "Settings: " + (s.read ? shownPath(s.file) : "none (" + shownPath(s.file) + " is not there), the built-in values");
}

// The folder of a list: the one `flag` names, else the one of the settings.
// From the app's folder when it is not absolute.
inline std::filesystem::path folderOf(int argc, char** argv, std::string_view flag, const std::string& configured) {
    requireAtMostOnce(argc, argv, flag, "a run has one");
    return platform::appPath(argValue(argc, argv, flag, configured.c_str()));
}

// The two flags of one thing: at most one of them, each at most once.
inline void requireOneOf(int argc, char** argv, std::string_view nameFlag, std::string_view pathFlag) {
    requireAtMostOnce(argc, argv, nameFlag, "a run takes one");
    requireAtMostOnce(argc, argv, pathFlag, "a run takes one");
    if (hasFlag(argc, argv, nameFlag) && hasFlag(argc, argv, pathFlag))
        throw std::invalid_argument(std::string(nameFlag) + " and " + std::string(pathFlag)
                                    + " name the same thing: give one of them");
}

// The LoRA of the LoRA folder named `name`: a file name of the list, with or
// without its extension. Throws with the names there are.
inline std::string loraNamed(const std::filesystem::path& lorasDir, const std::string& name) {
    namespace fs = std::filesystem;
    std::string known;
    for (const lora_catalog::Entry& e : lora_catalog::scan(lorasDir).loras) {
        const fs::path file(e.path);
        if (file.filename().string() == name || file.stem().string() == name) return e.path;
        known += (known.empty() ? "" : ", ") + file.stem().string();
    }
    throw std::invalid_argument("--lora: no LoRA named " + name + " in " + lorasDir.string() + " (there: "
                                + (known.empty() ? "none" : known)
                                + "); a file from elsewhere is given with --lora-file");
}

// The ControlNet of the ControlNet folder named `name` (its folder's name).
// Throws with the names there are.
inline std::string controlnetNamed(const std::filesystem::path& controlnetsDir, const std::string& name) {
    std::string known;
    for (const controlnet::Entry& e : controlnet::scan(controlnetsDir)) {
        if (e.id == name) return e.dir;
        known += (known.empty() ? "" : ", ") + e.id;
    }
    throw std::invalid_argument("--controlnet: no ControlNet named " + name + " in " + controlnetsDir.string()
                                + " (there: " + (known.empty() ? "none" : known)
                                + "); a folder from elsewhere is given with --controlnet-dir");
}

// The preset of the presets file named `name`: its name as the window shows
// it, or its id. Throws with the names there are; two presets of that name
// stop the command too, with their ids (an id names one of them).
inline Preset presetNamed(const std::filesystem::path& presetsFile, const std::string& name) {
    const std::optional<std::vector<Preset>> read = PresetManager::read(presetsFile.string());
    if (!read)
        throw std::invalid_argument("--preset: the presets cannot be read (no file, or not a JSON array): "
                                    + presetsFile.string());
    for (const Preset& p : *read)
        if (p.id == name) return p;
    std::vector<const Preset*> named;
    std::string                known;
    for (const Preset& p : *read) {
        if (p.name == name) named.push_back(&p);
        known += (known.empty() ? "" : ", ") + p.name;
    }
    if (named.size() == 1) return *named.front();
    if (named.size() > 1) {
        std::string ids;
        for (const Preset* p : named) ids += (ids.empty() ? "" : ", ") + p->id;
        throw std::invalid_argument("--preset: " + std::to_string(named.size()) + " presets are named " + name
                                    + ": give the id of one (" + ids + ")");
    }
    throw std::invalid_argument("--preset: no preset named " + name + " in " + presetsFile.string() + " (there: "
                                + (known.empty() ? "none" : known) + ")");
}

} // namespace headless
