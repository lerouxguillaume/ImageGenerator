#include "SheetLayout.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>

namespace sheet {

Layout layout(int count, int cell) {
    Layout l;
    count         = std::max(count, 1);
    l.cell        = std::clamp(cell, kMinCell, kMaxCell);
    l.columns     = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(count))));
    l.rows        = (count + l.columns - 1) / l.columns;
    l.gap         = std::max(4, l.cell / 32);
    l.labelHeight = std::max(18, l.cell / 16);
    l.width       = l.gap + l.columns * (l.cell + l.gap);
    l.height      = l.gap + l.rows * (l.cell + l.labelHeight + l.gap);
    return l;
}

Rect imageBox(const Layout& l, int index) {
    const int column = index % l.columns, row = index / l.columns;
    return {l.gap + column * (l.cell + l.gap), l.gap + row * (l.cell + l.labelHeight + l.gap), l.cell, l.cell};
}

Rect labelBox(const Layout& l, int index) {
    const Rect box = imageBox(l, index);
    return {box.x, box.y + box.h, box.w, l.labelHeight};
}

Rect fit(const Rect& box, int imageWidth, int imageHeight) {
    if (imageWidth <= 0 || imageHeight <= 0 || box.w <= 0 || box.h <= 0) return {};
    const double scale = std::min(static_cast<double>(box.w) / imageWidth,
                                  static_cast<double>(box.h) / imageHeight);
    const int w = std::clamp(static_cast<int>(std::lround(imageWidth * scale)), 1, box.w);
    const int h = std::clamp(static_cast<int>(std::lround(imageHeight * scale)), 1, box.h);
    return {box.x + (box.w - w) / 2, box.y + (box.h - h) / 2, w, h};
}

std::string label(const std::string& fileName, std::optional<std::int64_t> seed) {
    std::string text = std::filesystem::path(fileName).stem().string();
    if (seed) text += "  seed " + std::to_string(*seed);
    return text;
}

std::string batchSheetPath(const std::string& basePath) {
    const std::filesystem::path base(basePath);
    return (base.parent_path() / (base.stem().string() + "_sheet.png")).string();
}

std::string sheetFileName(std::int64_t ticks) {
    return "sheet_" + std::to_string(ticks) + ".png";
}

} // namespace sheet
