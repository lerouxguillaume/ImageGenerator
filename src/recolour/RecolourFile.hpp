#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "../failure/Notes.hpp"

// Recolouring a painted area of an image file into a new file.
//CPU only, no model.
namespace recolour {

struct Request {
    std::string sourcePath;
    std::string outputPath;
    // The area: a grey image of any size, white (above mid-grey) = recolour.
    // From a file, or handed over in memory (the brush of the window; used
    // when maskPath is empty).
    std::string               maskPath;
    std::vector<std::uint8_t> maskGrey;
    int                       maskW = 0;
    int                       maskH = 0;
    std::uint32_t colour  = 0x808080;   // 0xRRGGBB
    int           feather = -1;         // soft edge in pixels; -1 = by the size of the image
};

// Writes the source with its painted area recoloured, at the source's own
// size, with the source's generation data plus a `recolour` entry. Throws
// std::runtime_error when the image or the mask cannot be read, when nothing
// is painted, or when the file cannot be written.
// `notes`: told when the file is written without its generation data.
void recolourFile(const Request& request, failure::Notes* notes = nullptr);

} // namespace recolour
