#pragma once
// The Library's list of the output folder: when the folder is read again, and
// what changed between two reads, so that the page moves the images that
// changed and no other (a list given whole again would go back to its top at
// each image made). Headless: the files are read by gallery::scan, the window
// only shows the list (window::LibraryImages).
#include "../gallery/OutputGallery.hpp"

#include <chrono>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace library {

// What was seen of the folder at its last read.
struct Seen {
    bool                                           read = false;
    std::filesystem::path                          folder;
    std::optional<std::filesystem::file_time_type> changed;   // the folder's date, taken before the read
};

// Whether the folder is to be read: never read, another folder, or its date is
// another one. `changed`: its date now, none when it cannot be read, which is
// no change (a share that does not answer does not empty the Library).
bool due(const Seen& seen, const std::filesystem::path& folder,
         const std::optional<std::filesystem::file_time_type>& changed);

// Images that went, or came: `count` of them from row `at`, the rows being
// those once the steps before it are done.
struct Step {
    bool came  = false;
    int  at    = 0;
    int  count = 0;
    bool operator==(const Step&) const = default;
};

// The steps that make `fresh` of `old`, both in gallery::scan's order. A file
// written again under its name (another date) goes and comes. What came is
// read in `fresh` at the step's own rows.
std::vector<Step> stepsBetween(const std::vector<gallery::ImageEntry>& old,
                               const std::vector<gallery::ImageEntry>& fresh);

// "305 images", "1 image", "No images".
std::string countText(std::size_t count);
// "just now", "5 minutes ago", "1 day ago".
std::string agoText(std::chrono::seconds since);

}  // namespace library
