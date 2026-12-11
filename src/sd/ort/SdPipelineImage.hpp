#pragma once
// A run of the pipeline on an image in memory, for code inside src/sd/ that
// redraws a part of an image (the detailer). OpenCV in this header: the rest
// of the app uses SdPipeline.hpp.
#include "../core/GenerationParams.hpp"
#include "SdRun.hpp"

#include <opencv2/core.hpp>
#include <string>

namespace sd {

// What such a run reads and gives back, in place of files.
struct MemoryImages {
    cv::Mat source;   // BGR, 8-bit
    cv::Mat mask;     // grey, white = regenerate; empty = the whole image
    cv::Mat result;   // filled by the run; empty when it was stopped
};

class Pipeline;

// One Edit or inpainting run of `source`
// through `mask`, on `pipeline`, with the model of `modelDir` (kept loaded, as by
// Pipeline::run()). Returns the image, at the size of the run; an empty Mat when
// stopped. Nothing is written.
//
// `params` are those of Pipeline::run(), with these differences:
// - initImagePath must not be empty: it is what makes the run an Edit (the
//   step count, the generation data). Give the file the image comes from; it
//   is not opened. maskPath and maskGrey are not read either.
// - numImages is taken as 1.
// The size of the run is params.width x height as for any run: the source and
// the mask are stretched to it.
// Throws like Pipeline::run(), and when the model has no VAE encoder.
cv::Mat runPipelineOnImage(Pipeline& pipeline,
                           const std::string& prompt,
                           const std::string& neg_prompt,
                           const GenerationParams& params,
                           const std::string& modelDir,
                           const cv::Mat& source,
                           const cv::Mat& mask,
                           const RunHooks& hooks = {});

} // namespace sd
