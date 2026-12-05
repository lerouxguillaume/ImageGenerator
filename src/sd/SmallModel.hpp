#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/opencv.hpp>

// One small model that reads an image and gives numbers back: an upscaler, a
// detector. Opening the session, where it runs, the float type of its inputs
// and outputs and the image-to-tensor conversion are written here once; what
// the numbers mean is the caller's (sd/Upscaler.cpp, sd/PoseDetector.cpp).
// docs/10_pipeline/detection.md, "Running a small model"
namespace sd {

// Where a small model runs.
enum class SmallModelDevice {
    Cpu,
    // The graphics card in a CUDA build, with the heuristic cuDNN algorithm
    // search (the default exhaustive search takes whatever workspace it likes,
    // and the SD model may still hold most of the card). The CPU in every other
    // build, DirectML included, and when the CUDA provider cannot be loaded.
    GpuIfBuilt,
};

// One output of a run, always as float whatever the model's own type.
struct SmallTensor {
    std::vector<int64_t> shape;
    std::vector<float>   data;
};

class SmallModel {
public:
    // Opens the session. `logName` names the model in ONNX Runtime's own
    // messages and in the app's log. Throws std::runtime_error when the file is
    // not there, and lets Ort::Exception through (a file that is not a model,
    // out of GPU memory).
    SmallModel(const std::filesystem::path& onnxFile, SmallModelDevice device, const std::string& logName);

    // "CUDA" or "CPU": where it really runs.
    const std::string& deviceName() const { return deviceName_; }
    // The model's first input is fp16 (it is fed fp16; `run` converts).
    bool fp16Input() const { return fp16Input_; }
    std::size_t outputCount() const { return outputNames_.size(); }

    // One call: `data` is the model's first input, of this shape, as float.
    // Returns every output, in the model's order. `data` is not changed (ONNX
    // Runtime's API takes a pointer that is not const).
    std::vector<SmallTensor> run(std::vector<float>& data, const std::vector<int64_t>& shape);

private:
    Ort::Env                 env_;
    Ort::Session             session_{nullptr};
    Ort::MemoryInfo          memory_;
    std::string              deviceName_ = "CPU";
    std::string              inputName_;
    std::vector<std::string> outputNames_;
    std::vector<const char*> outputNamePtrs_;
    bool                     fp16Input_ = false;
};

// How the pixels of an 8-bit image become a model's input:
// value = (pixel - mean[c]) / scale[c], c being the channel in the order the
// model reads them.
struct PixelFormat {
    bool                 rgb   = true;                 // false: blue, green, red
    std::array<float, 3> mean  = {0.0f, 0.0f, 0.0f};
    std::array<float, 3> scale = {255.0f, 255.0f, 255.0f};   // the default gives 0 to 1
};

// `region` of `bgr` (8-bit, 3 channels) as [3, h, w] planes in `out`, resized
// to hold them. Throws std::runtime_error on an image of another type or a
// region outside it.
void imageToPlanes(const cv::Mat& bgr, const cv::Rect& region, const PixelFormat& format,
                   std::vector<float>& out);

} // namespace sd
