#pragma once
#include <cstdint>
#include <optional>
#include <string>

// Contact sheet: several images side by side in one, to compare them. The
// rules only (the grid, where each image goes, the names): no image library,
// so domain_tests covers them. The drawing is in ContactSheet.{hpp,cpp}
// (docs/10_pipeline/contact_sheet.md).
namespace sheet {

inline constexpr int kDefaultCell = 512;   // side of a cell's image area, in pixels
inline constexpr int kMinCell     = 64;
inline constexpr int kMaxCell     = 2048;
inline constexpr int kMaxImages   = 64;

struct Rect {
    int x = 0, y = 0, w = 0, h = 0;
    bool operator==(const Rect&) const = default;
};

// The grid of a sheet of `count` images: as square as it can be, wider than
// tall when it cannot (2 = 2 x 1, 3 and 4 = 2 x 2, 5 and 6 = 3 x 2). Each cell
// is a square of `cell` pixels for the image and a strip under it for its
// label; `gap` pixels separate the cells and frame the sheet.
struct Layout {
    int columns = 0, rows = 0;
    int cell = 0, gap = 0, labelHeight = 0;
    int width = 0, height = 0;   // of the whole sheet
};
// `count` under 1 is 1; `cell` is brought into kMinCell..kMaxCell.
Layout layout(int count, int cell);

// The square of image `index` (0-based, row by row), and the strip of its label.
Rect imageBox(const Layout& l, int index);
Rect labelBox(const Layout& l, int index);

// Where an image of that size goes in `box`: whole, its ratio kept, centred,
// enlarged or reduced to touch two sides. A size of 0 gives an empty rectangle.
Rect fit(const Rect& box, int imageWidth, int imageHeight);

// Under an image: its file name without the extension, and its seed when the
// file says it ("img_17_2  seed 42").
std::string label(const std::string& fileName, std::optional<std::int64_t> seed);

// The sheet of a batch whose requested output path is `basePath`:
// "<stem>_sheet.png" next to the images ("img_17_1.png" ... -> "img_17_sheet.png").
std::string batchSheetPath(const std::string& basePath);

// File name of a sheet made at `ticks` from images picked in the gallery:
// "sheet_<ticks>.png".
std::string sheetFileName(std::int64_t ticks);

} // namespace sheet
