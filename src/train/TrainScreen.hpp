#pragma once
#include <cstddef>
#include <filesystem>
#include <string>
#include <vector>

#include "TrainChecks.hpp"
#include "TrainDataset.hpp"

// The rules of the Train screen that need no window: which folder can be
// opened as a dataset, the list of the datasets opened last, where each image
// of the grid goes, and the line that counts them. Covered by domain_tests.
// The drawing is src/views/TrainView, the events src/controllers/TrainController
// (docs/70_ui/ui_architecture.md, "Train screen").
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

// ── The grid ─────────────────────────────────────────────────────────────────

inline constexpr float kGridCell  = 150.f;   // side of an image's square
inline constexpr float kGridLabel = 36.f;    // under it: the name, then the caption's start
inline constexpr float kGridGap   = 10.f;

// The grid of `count` images in a region `width` pixels wide: as many columns
// of kGridCell as fit (one at least), rows filled from the left.
struct GridLayout {
    int   columns = 1;
    int   rows    = 0;
    float height  = 0.f;   // of all the rows; 0 without an image
    bool operator==(const GridLayout&) const = default;
};
GridLayout gridLayout(float width, std::size_t count);

struct GridBox {
    float x = 0.f, y = 0.f, w = 0.f, h = 0.f;
    bool operator==(const GridBox&) const = default;
};
// Image `index` (row by row), from the grid's top left corner and before any
// scroll: its square, with the label strip under it (`h` holds both).
GridBox gridBox(const GridLayout& layout, std::size_t index);

// How far the grid can be scrolled in a region `viewHeight` pixels tall.
float gridMaxScroll(const GridLayout& layout, float viewHeight);

// The images with a row in view when the grid is scrolled by `scroll`:
// [first, last). Their thumbnails are the only ones read.
struct GridRange {
    std::size_t first = 0, last = 0;
    bool operator==(const GridRange&) const = default;
};
GridRange gridVisible(const GridLayout& layout, std::size_t count, float scroll, float viewHeight);

// The image under a point given from the grid's top left corner, the scroll
// added: its square or its label strip. kNoCell in a gap or past the last one.
inline constexpr std::size_t kNoCell = static_cast<std::size_t>(-1);
std::size_t gridCellAt(const GridLayout& layout, std::size_t count, float x, float y);

// The tick box of an image, in the top right corner of its square: a click in
// it ticks, a click elsewhere on the image opens it.
GridBox gridTickBox(const GridBox& cell);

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
