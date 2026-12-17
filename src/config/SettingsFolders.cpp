#include "SettingsFolders.hpp"

#include "../platform/ExecutablePath.hpp"

#include <system_error>

namespace settings {

std::optional<Folder> folderOf(std::string_view id) {
    for (const FolderSpec& spec : kFolders)
        if (spec.id == id) return spec.folder;
    return std::nullopt;
}

const FolderSpec& specOf(Folder folder) {
    for (const FolderSpec& spec : kFolders)
        if (spec.folder == folder) return spec;
    return kFolders[0];
}

const std::string& valueOf(const AppConfig& config, Folder folder) {
    switch (folder) {
        case Folder::Images:    return config.outputDir;
        case Folder::Loras:     return config.loraBaseDir;
        case Folder::Upscalers: return config.upscalerDir;
        case Folder::Guides:    return config.controlnetDir;
        case Folder::Detectors: return config.detectorDir;
    }
    return config.outputDir;
}

std::string& valueOf(AppConfig& config, Folder folder) {
    return const_cast<std::string&>(valueOf(static_cast<const AppConfig&>(config), folder));
}

std::string tidied(const std::string& typed) {
    const auto first = typed.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = typed.find_last_not_of(" \t\r\n");
    return typed.substr(first, last - first + 1);
}

std::string whyNotFolder(const std::string& typed, const std::filesystem::path& base) {
    const std::string folder = tidied(typed);
    if (folder.empty()) return "Type a folder, or choose one.";
    const std::string where = platform::absoluteFrom(folder, base);
    std::error_code   ec;
    if (std::filesystem::is_directory(where, ec)) return {};
    if (std::filesystem::exists(where, ec)) return where + " is a file, not a folder.";
    return "There is no folder at " + where + ".";
}

}  // namespace settings
