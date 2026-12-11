#pragma once
#include "OutputGallery.hpp"

#include <filesystem>
#include <string>
#include <vector>

// The gallery's thumbnails kept on disk, so that a start does not decode every
// image of the output folder in full again. These are the rules: where a
// thumbnail lives, when it is the image's, which ones go. Headless, so
// domain_tests covers them; the picture itself is made by gallery::ensureThumb
// (ThumbFile.hpp, OpenCV). The cache can be removed at any time: it is made
// again.
namespace gallery {

// A thumbnail fits a square of this many pixels: more than the gallery shows
// today (92), for a window with larger tiles.
inline constexpr int kThumbSide = 256;

// Where the thumbnails of an output folder are: `<dataDir>/thumbs/<16 hex
// digits>/`, the digits from the folder's path (the same at every start, not
// the same on another machine). In the app's own data folder, not among the
// user's images.
std::filesystem::path thumbCacheDir(const std::filesystem::path& dataDir,
                                    const std::filesystem::path& outputDir);

// The thumbnail of an image: `<cacheDir>/<the image's file name>.png`.
std::filesystem::path thumbPath(const std::filesystem::path& cacheDir, const std::filesystem::path& image);

// A thumbnail carries the date of the image it was made from: one whose date
// is another's, by 2 seconds or more (the image was written again under its
// name), is made again.
bool thumbFresh(const std::filesystem::path& thumb, const std::filesystem::path& image);
// Gives `thumb` the date of `image`. False when it could not.
bool stampThumb(const std::filesystem::path& thumb, const std::filesystem::path& image);

// Removes the thumbnails of images that are no longer in the folder (deleted,
// moved by hand), and what a cut write left. `images`: the folder's scan.
// Returns how many files went. Never throws.
int pruneThumbs(const std::filesystem::path& cacheDir, const std::vector<ImageEntry>& images);

} // namespace gallery
