#pragma once
// The folders of the Settings page: which of the settings they are, what each
// is for, and whether a folder typed or chosen can be one of them. Headless,
// covered by domain_tests; the page reads them through window::SettingsPage
// and a change is written by settings::Store.
//
// A folder is kept as it was typed (relative to the app's folder, or
// absolute, with the separators typed): what config.json holds is what the
// field showed. Only one that is there is taken: a folder that is not would
// leave a list empty, or the images nowhere, without a word.
#include "AppConfig.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace settings {

enum class Folder { Images, Loras, Upscalers, Guides, Detectors };

struct FolderSpec {
    Folder           folder;
    std::string_view id;      // as the page and its commands name it
    std::string_view label;
    std::string_view note;    // what it is for, under the label
};

// In the order of the page.
inline constexpr FolderSpec kFolders[] = {
    {Folder::Images, "images", "Images", "Where each image is written; what the Library shows"},
    {Folder::Loras, "loras", "LoRAs", "The .safetensors files offered in Create"},
    {Folder::Upscalers, "upscalers", "Upscalers", "Those of Upscale and of the hires pass"},
    {Folder::Guides, "guides", "Guides", "The ControlNets, a folder each"},
    {Folder::Detectors, "detectors", "Detectors", "What reads a pose or a depth from a photo"},
};

// The folder of that id; none for another id.
std::optional<Folder> folderOf(std::string_view id);
const FolderSpec&     specOf(Folder folder);

// The setting that holds it.
const std::string& valueOf(const AppConfig& config, Folder folder);
std::string&       valueOf(AppConfig& config, Folder folder);

// What is kept of a folder typed: without the spaces around it.
std::string tidied(const std::string& typed);

// Why `typed` cannot be the folder, "" when it can: none typed, nothing
// there, or a file there. Relative to `base` (the app's folder). Nothing is
// made: a folder typed wrong does not appear on the disk.
std::string whyNotFolder(const std::string& typed, const std::filesystem::path& base);

}  // namespace settings
