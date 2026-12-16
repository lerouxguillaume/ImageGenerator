#pragma once
// The favourites of an output folder: the file names of the images that have a
// heart, in one small file of that folder. Not in the images: they are never
// written again, and one of another tool (a JPEG) can be a favourite too. So
// an image renamed or moved outside the app loses its heart; one deleted keeps
// its line, and has its heart again when it is restored. Headless.
#include <filesystem>
#include <set>
#include <string>

namespace gallery {

// {"version": 1, "favourites": ["img_1.png", ...]}, beside the images; its
// save before is in `.bak`.
inline constexpr const char* kFavouritesFile = "favourites.json";

struct Favourites {
    std::set<std::string> names;
    // Why the file that is there could not be read; "" when it was, or when
    // there is none. It is then never written over.
    std::string error;
};

// Never throws.
Favourites readFavourites(const std::filesystem::path& outputDir);

// Gives an image of the folder its heart, or takes it: the file is read again
// first, so that what another instance wrote meanwhile stays. `error` says why
// it was not written; `names` is then what the file holds. Never throws.
Favourites setFavourite(const std::filesystem::path& outputDir, const std::string& name, bool favourite);

}  // namespace gallery
