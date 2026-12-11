#include "SmallModel.hpp"
#include "../../failure/Failure.hpp"
#include "SdUtils.hpp"
#include "../../managers/Logger.hpp"

#include <algorithm>
#include <stdexcept>
#include <thread>
#include <opencv2/core.hpp>

namespace sd {

SmallModel::SmallModel(const std::filesystem::path& onnxFile, SmallModelDevice device,
                       const std::string& logName)
    : env_(ORT_LOGGING_LEVEL_WARNING, logName.c_str()),
      memory_(Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault)) {
    if (!std::filesystem::exists(onnxFile))
        throw failure::Error(failure::input("Model file not found: " + onnxFile.string()));

    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
#if defined(USE_CUDA)
    if (device == SmallModelDevice::GpuIfBuilt) try {
        OrtCUDAProviderOptions cuda;
        cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        opts.AppendExecutionProvider_CUDA(cuda);
        deviceName_ = "CUDA";
    } catch (const Ort::Exception& e) {
        Logger::info(logName + ": CUDA EP unavailable, using the CPU: " + e.what());
    }
#else
    (void)device;   // DirectML builds: CPU for now (not tried on DML).
#endif
    session_ = Ort::Session(env_, onnxFile.c_str(), opts);

    Ort::AllocatorWithDefaultOptions alloc;
    inputName_ = session_.GetInputNameAllocated(0, alloc).get();
    fp16Input_ = session_.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType()
                 == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    const std::size_t outputs = session_.GetOutputCount();
    outputNames_.reserve(outputs);
    for (std::size_t i = 0; i < outputs; ++i)
        outputNames_.emplace_back(session_.GetOutputNameAllocated(i, alloc).get());
    for (const std::string& name : outputNames_) outputNamePtrs_.push_back(name.c_str());
}

std::vector<SmallTensor> SmallModel::run(std::vector<float>& data, const std::vector<int64_t>& shape) {
    std::vector<Ort::Float16_t> half;
    Ort::Value input{nullptr};
    if (fp16Input_) {
        half  = toFp16(data);
        input = Ort::Value::CreateTensor<Ort::Float16_t>(memory_, half.data(), half.size(),
                                                         shape.data(), shape.size());
    } else {
        input = Ort::Value::CreateTensor<float>(memory_, data.data(), data.size(),
                                                shape.data(), shape.size());
    }
    const char* inputName = inputName_.c_str();
    auto outputs = session_.Run(Ort::RunOptions{nullptr}, &inputName, &input, 1,
                                outputNamePtrs_.data(), outputNamePtrs_.size());

    std::vector<SmallTensor> result;
    result.reserve(outputs.size());
    for (Ort::Value& value : outputs) {
        const auto info = value.GetTensorTypeAndShapeInfo();
        SmallTensor tensor;
        tensor.shape = info.GetShape();
        const std::size_t count = info.GetElementCount();
        tensor.data.resize(count);
        if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            const auto* raw = value.GetTensorData<Ort::Float16_t>();
            for (std::size_t i = 0; i < count; ++i) tensor.data[i] = static_cast<float>(raw[i]);
        } else if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
            const auto* raw = value.GetTensorData<float>();
            std::copy(raw, raw + count, tensor.data.begin());
        } else {
            throw std::runtime_error("Model output is neither fp32 nor fp16: " + outputNames_[result.size()]);
        }
        result.push_back(std::move(tensor));
    }
    return result;
}

void imageToPlanes(const cv::Mat& bgr, const cv::Rect& region, const PixelFormat& format,
                   std::vector<float>& out) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::logic_error("imageToPlanes: the image is empty or not 8-bit colour");
    if (region.width < 1 || region.height < 1 || region.x < 0 || region.y < 0
        || region.x + region.width > bgr.cols || region.y + region.height > bgr.rows)
        throw std::logic_error("imageToPlanes: the region is outside the image");

    const std::size_t plane = static_cast<std::size_t>(region.height) * region.width;
    out.resize(3 * plane);
    // The image's channel (0 = blue) each plane of the model reads.
    const std::array<int, 3> source = format.rgb ? std::array<int, 3>{2, 1, 0} : std::array<int, 3>{0, 1, 2};
    for (int y = 0; y < region.height; ++y) {
        const auto* row = bgr.ptr<cv::Vec3b>(region.y + y) + region.x;
        for (int x = 0; x < region.width; ++x) {
            const std::size_t i = static_cast<std::size_t>(y) * region.width + x;
            for (std::size_t c = 0; c < 3; ++c)
                out[c * plane + i] = (static_cast<float>(row[x][source[c]]) - format.mean[c]) / format.scale[c];
        }
    }
}

} // namespace sd
