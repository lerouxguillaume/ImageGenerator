#pragma once
// A run of the pipeline on an image in memory, for code inside src/sd/ that
// redraws a part of an image (the detailer). OpenCV in this header: the rest
// of the app uses SdPipeline.hpp.
#include "SdPipeline.hpp"
#include "Upscaler.hpp"
#include "../../gallery/ImageMetadata.hpp"

#include <opencv2/core.hpp>
#include <string>

namespace sd {

// What such a run reads and gives back, in place of files.
struct MemoryImages {
    cv::Mat source;   // BGR, 8-bit
    cv::Mat mask;     // grey, white = regenerate; empty = the whole image
    cv::Mat result;   // filled by the run; empty when it was stopped
    // The source is a finished image given the hires pass (runHiresOnImage):
    // no base pass, and `hires` is what the pass was, for its data.
    bool    sharpen = false;
    gallery::GenerationRecord::Hires hires = {};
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

// `bgr` (8-bit, 3 channels) enlarged by `upscaler`, by the pipeline's image
// engine (EngineRun.hpp), which loads the upscaler for the call and lets it
// go. The model the engine keeps is not released here: the caller decides.
// Waits for a run on another thread. An empty Mat when stopped (between two
// tiles). Throws failure::Error: no engine, a file it cannot use, the card full.
cv::Mat upscaleOnEngine(Pipeline& pipeline, const cv::Mat& bgr, const upscale::UpscalerInfo& upscaler,
                        UpscaleProgress progress = {}, std::stop_token stopToken = {}, bool onCpu = false);

// The hires pass of `request.params` alone, given to `image` (Sharpen detail):
// a finished image, or one an upscaler enlarged. `request` is that of a run
// without a source image, params.width x height the size the image was made at,
// from which the pass takes its own. The seed is the image's. Returns the
// image and what the pass was; an empty image when stopped. Nothing is
// written. Throws like Pipeline::run(), and when the model cannot run the pass.
struct HiresOnImage {
    cv::Mat                          image;
    gallery::GenerationRecord::Hires hires;
};
HiresOnImage runHiresOnImage(Pipeline& pipeline,
                             const RunRequest& request,
                             const cv::Mat& image,
                             const RunHooks& hooks = {});

} // namespace sd
