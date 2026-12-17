#pragma once
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "TrainChecks.hpp"
#include "TrainDataset.hpp"

// The rules of the Train screen that need no window: which folder can be
// opened as a dataset, the list of the datasets opened last, where a new one
// is made, what the grid says of an image, and the lines that count them.
// Covered by domain_tests. The window reads them through window::DatasetImages
// (docs/ui.md, "Train screen", is the SFML window's).
namespace train {

// ── Which folder ─────────────────────────────────────────────────────────────

// The same folder written two ways ("a/b", "a/b/", "a/./b", through a link when
// both exist; on Windows whatever the case of the letters).
bool sameFolder(const std::filesystem::path& a, const std::filesystem::path& b);

// Why `folder` cannot be opened as a dataset; empty when it can. A dataset is
// any folder but the output folder itself (a folder inside it is one).
// Opening writes nothing to the folder.
std::string openRefusal(const std::filesystem::path& folder, const std::filesystem::path& outputDir);

// ── The datasets opened last (config.json, `trainDatasets`) ──────────────────

inline constexpr std::size_t kMaxRecentDatasets = 6;

// `recent` with `folder` first: taken from where it was when it is already in
// the list (sameFolder), the oldest dropped past kMaxRecentDatasets. An empty
// `folder` changes nothing.
std::vector<std::string> withRecent(std::vector<std::string> recent, const std::string& folder);

// The image of a list that is none of them.
inline constexpr std::size_t kNoCell = static_cast<std::size_t>(-1);

// The name a dataset is shown by: its folder's own ("a/b/" is "b").
std::string datasetName(const std::string& folder);

// ── A new dataset ────────────────────────────────────────────────────────────

// Where "New dataset" makes its folder: beside the dataset opened last (the
// parent of `recent`'s first). Empty when none was opened: the user is asked
// where.
std::filesystem::path newDatasetRoot(const std::vector<std::string>& recent);

// Why no folder can be named `name`; empty when one can.
std::string datasetNameRefusal(std::string_view name);
// Why a dataset named `name` cannot be made in `root`; empty when it can.
std::string newDatasetRefusal(const std::filesystem::path& root, std::string_view name);

// ── An image of the grid ─────────────────────────────────────────────────────

// Ticked: it goes into the training. Not ticked: the user took it out. No
// caption: it cannot go, and has no tick.
enum class ImageMark { Used, LeftOut, NoCaption };
ImageMark markOf(const DatasetImage& image);

// Under the image: its caption, or "Needs a caption".
std::string captionLine(const DatasetImage& image);

// After images were copied into a dataset: "3 images added to kael", and the
// ones that could not be: "; 1 not copied: <why>". Empty when nothing was
// given.
std::string addedLine(std::size_t added, int failed, const std::string& firstError, const std::string& dataset);

// ── The caption editor ───────────────────────────────────────────────────────

// Under the caption field: "12 of 75 tokens", and past the 75 the training
// reads (kCaptionTokens) "82 of 75 tokens: the training reads the first 75".
std::string tokensLine(int tokens);
bool        tokensOver(int tokens);

// The next image without a caption after `from`, going round to the start;
// kNoCell when no other image lacks one.
std::size_t nextWithoutCaption(const Dataset& dataset, std::size_t from);

// ── The training page ────────────────────────────────────────────────────────

// Beside the length: "each image is seen about 100 times, about 33 min, 10
// files". Without an image that goes in: "no image goes into the training".
std::string lengthNote(const CheckReport& report);

// "20 of 23 images go into the training".
std::string usedLine(const CheckReport& report, std::size_t datasetImages);

// While a run trains: "4 min so far, about 29 min left". `trainingSeconds` is
// the time since the first step; the rest is worked out of the steps made, and
// left out before the first one ("40 s so far").
std::string runTimeText(double elapsedSeconds, double trainingSeconds, int step, int total);

// ── What the screen says of a dataset ────────────────────────────────────────

// "23 images: 21 used, 2 without a caption (not used)", with ", 1 taken out"
// when the user's ticks leave some out. An empty folder: "No image in this
// folder (.png, .jpg, .jpeg, .webp)".
std::string countsLine(const Dataset& dataset);

} // namespace train
