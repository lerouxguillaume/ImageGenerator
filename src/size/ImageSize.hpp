#pragma once
#include <array>
#include <optional>
#include "../enum/enums.hpp"

// Headless rules of the size of a generated image: which sizes a model family
// can be asked for, the sizes offered by name, the size of an Edit, and the
// ceiling of the hires pass. No SFML, no OpenCV and no ONNX Runtime, so
// domain_tests covers it; the pipeline and the settings panel only call into
// here. docs/10_pipeline/image_size.md
namespace imagesize {

// Both sides of a run are multiples of this: the SD 1.5 UNet halves the latent
// three times (pixels / 64), SDXL twice (pixels / 32); 64 serves both.
inline constexpr int kStep = 64;

struct Size {
    int w = 0;
    int h = 0;
    bool operator==(const Size&) const = default;
    long long pixels() const { return static_cast<long long>(w) * h; }
};

// What a family can be asked for. `maxPixels` is a count of pixels, not a
// side: a wide image may be longer than a square one.
struct Limits {
    int       native    = 512;   // the side the family was trained at
    int       minSide   = 256;
    int       maxSide   = 1024;
    long long maxPixels = 1024LL * 1024;
};
Limits limits(ModelType type);
Size   native(ModelType type);

// A size as it can be run: each side rounded to a multiple of kStep and kept
// within the family's sides, then both reduced together, the ratio kept, while
// the image has more pixels than the family allows.
Size snap(Size asked, ModelType type);

// The size a run uses for what was asked: 0 on a side = the family's own.
Size effective(Size asked, ModelType type);

// The sizes offered by name. The same names in every family, at about the
// number of pixels the family was trained at.
struct NamedSize {
    const char* name;
    Size        size;
};
inline constexpr int kNamedCount = 5;
const std::array<NamedSize, kNamedCount>& named(ModelType type);
// Which named size this is (0 on a side = the family's own); -1 = none.
int namedIndex(Size size, ModelType type);

// A size kept across a change of model: one that is a named size of the other
// family becomes the size of that name in this one (512 x 768 on SDXL would be
// a quarter of the image the model was trained for). A size without a name:
// - `from` known (the model changed by hand) and another family: scaled by the
//   two families' own sides (half from SDXL to SD 1.5, double the other way),
//   its shape kept, to a size that can be run: 1536 x 1024 becomes 768 x 512;
// - `from` known and the same family: kept, whatever it is;
// - `from` not known (a preset, Reuse): kept when the family can run it, else
//   brought inside the family's limits with its shape, as an Edit's size is
//   (forSource). (QA pass 20, F5: 1536 x 1024 kept on SD 1.5 was cut side by
//   side to 1024 x 1024.)
Size fitFamily(Size size, ModelType type, std::optional<ModelType> from = std::nullopt);

// The size of an Edit: the source's own when it can be run as it is, else the
// nearest size that can, with the source's ratio.
Size forSource(int sourceW, int sourceH, ModelType type);

// Hires: the scale as it can be run on a base of this size. SDXL's second pass
// has a ceiling in pixels (that of 1536 x 1536, the validated maximum); SD 1.5
// has none. Never below 1.
float hiresScaleAllowed(Size base, float scale, ModelType type);

// The hires scale slider: it moves by kHiresScaleStep (0.05, as elsewhere;
// 0.1 until 2026-12-08, which left 1.25 out of reach). The end of the slider is
// `allowed` brought down to a whole step (1.22 gives 1.20), never under one
// step above 1. A position on the track is the nearest step, and the end of
// the track the end value itself.
inline constexpr float kHiresScaleStep = 0.05f;
float hiresSliderMax(float allowed);
float hiresSliderScale(float position, float sliderMax);   // position: 0 to 1 along the track

// Hires: the size of the second pass on a base of this size, the scale first
// brought to what hiresScaleAllowed gives. Each side goes to the nearest
// multiple of kStep and is always above the base's (a scale of 1.01 still
// gives a larger image). The pipeline and the line under the scale slider
// both take it from here.
Size hiresPassSize(Size base, float scale, ModelType type);

// An image brought to a size of another shape without being stretched: it is
// resized by one factor for both sides, the smallest that covers `to`, and what
// is over is cut, half on each side. `scaled` is the size after the resize,
// `left` / `top` where the part kept starts in it. Same shape: `scaled` is
// `to` and nothing is cut. The second pass of hires uses it: its size has each
// side on the grid, so not always the base's shape (768 x 512 at 1.2 gives
// 896 x 640), and at most half a grid step is lost on two opposite edges.
struct Cover {
    Size scaled;
    int  left = 0;
    int  top  = 0;
    bool operator==(const Cover&) const = default;
};
Cover coverOf(Size from, Size to);

// Hires: whether a second pass of this size is in the range measured slow, or
// out of memory, on the card (docs/10_pipeline/image_size.md, "Measured"):
// a card of 12 GB or less, and more pixels than 768 x 768 on SD 1.5, than
// 1152 x 1152 on SDXL. `cardMb` is the card's whole memory in MiB, 0 when it
// is not known: then never. To loosen once the sessions give back what they
// took (roadmap.md).
bool hiresPassSlow(Size pass, ModelType type, long long cardMb);

} // namespace imagesize
