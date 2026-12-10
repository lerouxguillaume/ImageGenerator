#include "DepthDetector.hpp"
#include "SmallModel.hpp"
#include "SdTiming.hpp"
#include "../../detect/DepthFit.hpp"
#include "../../managers/Logger.hpp"

#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace sd {

detect::DepthMap detectDepth(const cv::Mat& bgr, const detect::DetectorInfo& detector, std::stop_token stopToken) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::runtime_error("Detector: the image is empty or not 8-bit colour");
    const detect::StageInfo& stage = detect::depthModel(detector).depth;
    const detect::InputSize size =
        detect::depthInputSize(bgr.cols, bgr.rows, stage.side, stage.multiple, stage.maxSide);

    const auto t0 = Clock::now();
    Logger::info("=== detect depth === " + detector.name + " (" + detector.id + "), image "
                 + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows) + " read at "
                 + std::to_string(size.width) + "x" + std::to_string(size.height));

    SmallModel model(stage.onnxFile, SmallModelDevice::Cpu, "detector-depth");
    if (stopToken.stop_requested()) return {};

    cv::Mat input;
    cv::resize(bgr, input, {size.width, size.height}, 0, 0,
               size.width < bgr.cols || size.height < bgr.rows ? cv::INTER_AREA : cv::INTER_CUBIC);
    std::vector<float> planes;
    imageToPlanes(input, {0, 0, size.width, size.height}, {stage.rgb, stage.mean, stage.scale}, planes);
    std::vector<SmallTensor> outputs = model.run(planes, {1, 3, size.height, size.width});
    SmallTensor& out = outputs.front();
    // [1, h, w] or [1, 1, h, w].
    if (out.shape.size() < 3 || out.shape.size() > 4 || out.shape[0] != 1
        || (out.shape.size() == 4 && out.shape[1] != 1))
        throw std::runtime_error("Detector: unexpected output shape of the depth model");
    detect::DepthMap depth;
    depth.height = static_cast<int>(out.shape[out.shape.size() - 2]);
    depth.width  = static_cast<int>(out.shape[out.shape.size() - 1]);
    if (depth.width < 1 || depth.height < 1
        || out.data.size() != static_cast<std::size_t>(depth.width) * static_cast<std::size_t>(depth.height))
        throw std::runtime_error("Detector: the depth model gave no values");
    depth.nearness = std::move(out.data);
    detect::normalizeNearness(depth.nearness);
    Logger::info("Detector done in " + fmtMs(t0));
    return depth;
}

cv::Mat drawDepth(const detect::DepthMap& depth, int w, int h) {
    if (w < 1 || h < 1 || depth.width < 1 || depth.height < 1
        || depth.nearness.size() != static_cast<std::size_t>(depth.width) * static_cast<std::size_t>(depth.height))
        throw std::runtime_error("drawDepth: no depth map, or no size");
    // Stretched as floats, then made 8-bit: no banding from an early rounding.
    const cv::Mat values(depth.height, depth.width, CV_32FC1, const_cast<float*>(depth.nearness.data()));
    cv::Mat sized;
    if (depth.width == w && depth.height == h) sized = values;
    else cv::resize(values, sized, {w, h}, 0, 0, w < depth.width || h < depth.height ? cv::INTER_AREA : cv::INTER_CUBIC);
    cv::Mat grey;
    sized.convertTo(grey, CV_8UC1, 255.0);   // saturates: cubic can pass 0 and 1 by a little
    cv::Mat out;
    cv::cvtColor(grey, out, cv::COLOR_GRAY2BGR);
    return out;
}

} // namespace sd
