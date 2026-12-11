#pragma once
#include "DetectTypes.hpp"
#include "../failure/Failure.hpp"

#include <cstddef>
#include <vector>

// The output of a YOLOX object detector turned into boxes. Headless, covered
// by domain_tests.
namespace detect {

struct YoloxParams {
    int   classIndex   = 0;       // the class kept (0 = person in the COCO list)
    float candidateMin = 0.1f;    // boxes under this score are dropped before the overlap test
    float nms          = 0.45f;   // two boxes overlapping more than this are one object
    float scoreMin     = 0.3f;    // boxes under this score are dropped at the end
};

// `output` is the model's [rows, cols] tensor for an input of inputW x inputH
// pixels: one row per cell of the three grids (cells of 8, 16 and 32 pixels),
// each row x, y, w, h (relative to its cell), objectness, then one score per
// class. Returns the boxes of `classIndex`, in pixels of the model's input,
// best score first. An Input failure when rows or cols are not those of such a
// model (the detector's file is not what its description says). Throws
// std::logic_error on no output or an input under 32 pixels: the caller's to
// give.
failure::Result<std::vector<PixelBox>> decodeYolox(const float* output, std::size_t rows, std::size_t cols,
                                  int inputW, int inputH, const YoloxParams& params);

// Overlap removal: the boxes kept, best score first. A box is dropped when it
// overlaps a kept one by more than `threshold` (intersection over union).
std::vector<PixelBox> nonMaxSuppression(std::vector<PixelBox> boxes, float threshold);

} // namespace detect
