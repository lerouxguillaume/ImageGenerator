#pragma once
#include "../failure/Failure.hpp"

#include <array>
#include <optional>
#include <string>
#include <vector>

// A prompt per region of the image. At
// each step the UNet is run once per region, on the whole latent with that
// region's text, and the results are mixed per latent cell. Here the rules:
// what a region is, the text it is run with, and the weight of each run in
// each cell. No image library and no model, so domain_tests covers it.
namespace region {

// A rectangle in fractions of the image (0 = left / top, 1 = right / bottom)
// and the text of what is drawn there. Fractions: the base pass and the hires
// pass each make their weights at their own latent size.
struct Region {
    float       x0 = 0.0f, y0 = 0.0f, x1 = 1.0f, y1 = 1.0f;
    std::string text;
    bool operator==(const Region&) const = default;
};

// Each region is one more UNet run per step.
inline constexpr int   kMaxRegions = 4;
// The smallest side of a region, as a fraction of the image's.
inline constexpr float kMinSide    = 0.05f;
// The most the run with the main prompt alone can weigh: at 1 the regions
// would do nothing.
inline constexpr float kMaxBase    = 0.9f;

// Whether the regions can be run, and why not (an Input failure): more than
// kMaxRegions, a rectangle outside the image or under kMinSide on a side, a
// region without text, a base weight outside [0, kMaxBase]. No region at all
// is fine (a plain run), then the base weight is not looked at.
failure::Result<void> check(const std::vector<Region>& regions, float base);

// The text a region is run with: the region's own, then the main prompt
// ("an elf" + "forest at dusk, storybook illustration" = "an elf, forest at
// dusk, storybook illustration"). What is drawn there comes first: CLIP gives
// the start of a text the most weight. The region's text alone when the main
// prompt is empty.
std::string textOf(const std::string& mainPrompt, const Region& region);

// The region a point of the image is in (fractions of the image), nullptr when
// it is in none: the smallest of those that hold it, the first of equal ones.
// What the detailer asks for the centre of a face.
const Region* regionAt(const std::vector<Region>& regions, float x, float y);

// The weight of each run in each latent cell (row by row, latentW x latentH
// values per map). In every cell the weights add up to 1.
struct Weights {
    std::vector<std::vector<float>> regions;   // one map per region, in their order
    std::vector<float>              rest;      // the run with the main prompt alone
    bool                            restUsed = false;   // some cell of `rest` is above 0
};

// The width of the soft border between two regions, in latent cells: a
// sixteenth of the shorter side, 2 at least (4 cells at 512 px, 8 at 1024).
int softCells(int latentW, int latentH);

// - A region weighs 1 inside its rectangle and 0 outside, with a soft border
//   of softCells() centred on each of its edges. An edge on the image's own
//   border is not softened.
// - Where regions overlap, each gets its share of the cell.
// - What no region covers goes to the main prompt alone (`rest`).
// - `base` (0 to kMaxBase) is given to the main prompt alone in every cell,
//   the regions sharing what is left: it holds the image together, at the
//   price of one more UNet run per step. With base 0 and regions that cover
//   the image, `restUsed` is false and that run is not made.
Weights weights(const std::vector<Region>& regions, int latentW, int latentH, float base);

// The rectangle with its numbers rounded to four decimals, and the same for a
// base weight: what the generation data keeps of a number. A run uses the
// rounded values, so the image is made again from its data exactly.
Region rounded(Region region);
float  rounded(float base);

// Where a region is, in words: "left half", "right half", "top half", "bottom
// half", "left third", "middle third", "right third" (the three columns of the
// card), "whole image", else "25 to 75 % across, 0 to 50 % down". For the Info
// column.
std::string place(const Region& region);

// ── The layouts of the window ─────────────────────────────────────────────────
// The REGIONS card does not take rectangles: it offers a few ways to cut the
// image into equal parts, with one text field per part.
enum class Layout { Columns2, Columns3, Rows2 };
inline constexpr std::array<Layout, 3> kLayouts = {Layout::Columns2, Layout::Columns3, Layout::Rows2};
// The most parts a layout has: the card holds that many texts.
inline constexpr int kMaxParts = 3;

int         partCount(Layout layout);
// The rectangle of a part, without a text.
Region      partRect(Layout layout, int part);
// "Left | Right", "3 columns", "Top | Bottom": the button of a layout.
const char* layoutLabel(Layout layout);
// "Left", "Middle", "Right", "Top", "Bottom": the label of a part's field.
const char* partLabel(Layout layout, int part);
// "columns2", "columns3", "rows2": as a preset keeps a layout.
const char*           layoutId(Layout layout);
std::optional<Layout> layoutFromId(const std::string& id);

// What the card holds: a layout and the text of each of its parts (those past
// the layout's count are kept but not used).
struct Card {
    Layout                             layout = Layout::Columns2;
    std::array<std::string, kMaxParts> texts;
    bool operator==(const Card&) const = default;
};

// The card when the user chooses another layout: a layout of two parts shows
// the first and the last text, the middle one is the text put aside (third
// place, not shown) and comes back with three columns. So `Right` stays the
// right text from two columns to three and back, and `Left | Right` gives `Top |
// Bottom` as it is. (QA pass 20, D1: kept by position, the middle text came
// under `Right` and the right one was hidden.)
Card withLayout(Card card, Layout layout);

// The regions of a card: one per part with a text, in the order of the parts.
// A part left empty gives no region: it goes to the main prompt alone. So a
// card without any text gives none, a plain run.
std::vector<Region> fromCard(const Card& card);

// The card that gives these regions, when they are the parts of one layout
// (each region a different part); none for other rectangles, or no region.
std::optional<Card> cardOf(const std::vector<Region>& regions);

// "left 0 to 0.5, top 0 to 1: an elf", for the log.
std::string describe(const Region& region);

} // namespace region
