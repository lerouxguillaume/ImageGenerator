#pragma once
// A run of the pipeline on an image in memory, for code inside src/sd/ that
// redraws a part of an image (the detailer). OpenCV in this header: the rest
// of the app uses SdPipeline.hpp.
#include "SdPipeline.hpp"

#include <opencv2/core.hpp>
#include <string>

namespace sd {

// What such a run reads and gives back, in place of files.
struct MemoryImages {
    cv::Mat source;   // BGR, 8-bit
    cv::Mat mask;     // grey, white = regenerate; empty = the whole image
    cv::Mat result;   // filled by the run; empty when it was stopped
};

// One Edit or inpainting run of `source` through `mask`, on `pipeline`, with the
// model of `request.modelDir` (kept loaded, as by Pipeline::run()). Returns the
// image, at the size of the run; an empty Mat when stopped. Nothing is written.
//
// `request` is that of Pipeline::run(), with these differences:
// - params.initImagePath must not be empty: it is what makes the run an Edit
//   (the step count, the generation data). Give the file the image comes
//   from; it is not opened. maskPath and maskGrey are not read either.
// - params.numImages is taken as 1, and outputPath is not read.
// The size of the run is params.width x height as for any run: the source and
// the mask are stretched to it.
// Throws like Pipeline::run(), and when the model has no VAE encoder.
cv::Mat runPipelineOnImage(Pipeline& pipeline,
                           const RunRequest& request,
                           const cv::Mat& source,
                           const cv::Mat& mask,
                           const RunHooks& hooks = {});

} // namespace sd
