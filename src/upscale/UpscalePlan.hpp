#pragma once
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

// Headless rules of the image upscaler: which upscaler files exist and what
// they say about themselves, and how an image is cut into tiles and put back
// together. No Qt, no OpenCV and no ONNX Runtime, so domain_tests covers it;
// the code that runs the model only calls into here.
namespace upscale {

inline constexpr int kDefaultScale   = 4;
inline constexpr int kDefaultTile    = 256;   // side of a tile given to the model, in source pixels
inline constexpr int kDefaultOverlap = 16;    // source pixels shared by two neighbouring tiles

// What an upscaler's file is: the image engine reads no other kind (a .pth
// file is a pickle, which it never opens).
inline constexpr std::string_view kUpscalerExtension = ".safetensors";

// One upscaler: a .safetensors file, plus what its description file says. The
// description file is "<stem>.json" next to the model and is optional: without
// it (or with a field missing or of the wrong type) the defaults apply and the
// name is the file stem.
struct UpscalerInfo {
    std::string id;            // file stem; what the config stores
    std::string path;          // the .safetensors file
    std::string name;          // shown to the user
    std::string description;   // one line: what it is good at
    std::vector<std::string> tags;   // "photo", "anime", "general", "fast", ...
    int scale   = kDefaultScale;
    int tile    = kDefaultTile;
    int overlap = kDefaultOverlap;
    // GPU memory the model takes at this tile size, in MiB, as measured; 0 =
    // not known. Used to tell, before a run, whether it fits (gpu::fitsBeside).
    int vramMb  = 0;
    std::string source;        // where the file comes from
    std::string license;
    bool operator==(const UpscalerInfo&) const = default;
};

// The upscaler described by one file (reads "<stem>.json" if present).
// Never throws.
UpscalerInfo describe(const std::filesystem::path& file);

// The upscaler files directly inside `dir`, sorted by id. Not recursive. A
// missing or unreadable directory gives an empty list.
std::vector<UpscalerInfo> scan(const std::filesystem::path& dir);

// What tells that the upscalers of `dir` changed: the name, size and date of
// each upscaler file and of each .json description, sorted. Two equal stamps:
// nothing to scan again. A missing folder gives an empty stamp. Never throws.
std::string stamp(const std::filesystem::path& dir);

// The upscaler with this id; otherwise the first of the list; nullptr when the
// list is empty.
const UpscalerInfo* select(const std::vector<UpscalerInfo>& list, const std::string& id);

// Start offsets of the tiles along one axis of `length` pixels. A length that
// fits in one tile gives {0} (that tile is then `length` wide, not `tile`).
// Otherwise tiles advance by tile - overlap and the last one is moved back so
// that it ends exactly at `length`: every tile is full-size and none reads
// outside the image.
std::vector<int> tileStarts(int length, int tile, int overlap);

// Number of tiles for an image of w x h pixels.
int tileCount(int width, int height, int tile, int overlap);

// Blend weights along one axis of an upscaled tile of `length` pixels: 1 in the
// middle, rising over `ramp` pixels at a side that touches a neighbour (fadeIn
// = the start side, fadeOut = the end side). Weights are always > 0, so a pixel
// covered by one tile only keeps that tile's value after normalisation.
std::vector<float> blendWeights(int length, int ramp, bool fadeIn, bool fadeOut);

} // namespace upscale
