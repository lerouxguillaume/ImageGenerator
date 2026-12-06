#pragma once
#include "SheetLayout.hpp"

#include <string>
#include <vector>

// Contact sheet: the drawing (docs/10_pipeline/contact_sheet.md). CPU only, no
// model.
namespace sheet {

// Reads the images at `paths` (2 to kMaxImages, in that order) and writes one
// PNG at `outputPath` with all of them side by side on a dark ground, each in
// a square of `cell` pixels with its name and seed under it. The sheet carries
// no generation data. Throws std::runtime_error when there are too few or too
// many images, when one cannot be read, or when the sheet cannot be written.
void writeSheet(const std::vector<std::string>& paths, const std::string& outputPath,
                int cell = kDefaultCell);

} // namespace sheet
