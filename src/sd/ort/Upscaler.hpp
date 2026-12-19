#pragma once
#include "../../failure/Notes.hpp"
#include "../../upscale/UpscalePlan.hpp"

#include "../../job/Reported.hpp"
#include <atomic>
#include <opencv2/core.hpp>
#include <stop_token>

// Runs an image upscaler model (Real-ESRGAN family) over an image, tile by
// tile. The rules (which files, tile grid, blend weights) are the headless
// upscale::UpscalePlan. The Upscale action (upscaleFile) is run by the image
// engine (sd::upscaleOnEngine); upscaleImage is the ONNX Runtime one, left
// for the runs of the ONNX path (its hires pass, Sharpen detail).
namespace sd {

class Pipeline;

struct UpscaleProgress {
    jobs::Reported<int>* tilesDone  = nullptr;   // counts up to *tilesTotal
    jobs::Reported<int>* tilesTotal = nullptr;   // set before the first tile
};

// `bgr` (8-bit, 3 channels) enlarged by the model's scale, on ONNX Runtime,
// from the .onnx file of the upscaler's name. The session is
// created for this call and released before it returns, so nothing stays in
// GPU memory. The model runs on the GPU in a CUDA build and on the CPU
// otherwise.
// Returns an empty Mat when `stopToken` asked to stop (checked between tiles).
// Throws std::runtime_error on an image or a model it cannot use, and lets
// Ort::Exception through (out of GPU memory, a file that is not a model).
// `onCpu`: run on the CPU even in a CUDA build (when the card has no room).
cv::Mat upscaleImage(const cv::Mat& bgr,
                     const upscale::UpscalerInfo& upscaler,
                     UpscaleProgress progress = {},
                     std::stop_token stopToken = {},
                     bool onCpu = false);

// The Upscale action on a file: `sourcePath` enlarged `scale` times and saved
// as a PNG at `outputPath`. `scale` is 1 to the model's own; below the model's
// own, the model's result is shrunk (area resize).
// The source's generation data, when it has some, is copied into the new file
// with an "upscale" entry added (gallery::GenerationRecord::Upscale); a source
// without data gives a file without data.
// Releases the SD model `pipeline` keeps loaded first (Pipeline::releaseModels),
// which waits for a generation that runs: the window starts both from the one
// generation thread.
// Returns false, with nothing written, when stopped. Throws what the engine's
// request fails with (failure::Error), and when the source cannot be read or
// the result cannot be written.
[[nodiscard]] bool upscaleFile(Pipeline& pipeline,
                 const std::string& sourcePath,
                 const std::string& outputPath,
                 const upscale::UpscalerInfo& upscaler,
                 int scale,
                 UpscaleProgress progress = {},
                 std::stop_token stopToken = {},
                 failure::Notes* notes = nullptr);

} // namespace sd
