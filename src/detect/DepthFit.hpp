#pragma once
#include <vector>

// The rules of a depth model that are not the model: the size of image it is
// given, and its output as values of 0 to 1. Headless, covered by domain_tests.
// docs/10_pipeline/detection.md
namespace detect {

struct InputSize {
    int width  = 0;
    int height = 0;
    bool operator==(const InputSize&) const = default;
};

// The size a depth model reads an image at: the image's shape, its short side
// at `side` pixels, each side rounded to the nearest multiple of `multiple`
// (and never under one). A very long image is made smaller so that its long
// side is no more than `maxSide`. Throws std::invalid_argument on a size or a
// multiple under 1, or a `maxSide` under `side`.
InputSize depthInputSize(int imageW, int imageH, int side, int multiple, int maxSide);

// The model's values (higher = nearer, in no fixed unit) stretched to 0 to 1:
// the lowest becomes 0, the highest 1. A value that is not a number counts as
// the farthest. When all are equal (a flat image) all become 0.
void normalizeNearness(std::vector<float>& values);

} // namespace detect
