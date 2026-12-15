#include "Sharpen.hpp"

#include "OrtFailureError.hpp"
#include "SdPipelineImage.hpp"
#include "SdRunOutput.hpp"
#include "Upscaler.hpp"
#include "../../failure/Failure.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../gpu/GpuMemoryMonitor.hpp"
#include "../../managers/Logger.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace sd {
namespace {

// What a step counter counts changes: back to 0 first, so that the steps of
// the one before are never read as the next one's.
void count(const RunHooks& hooks, jobs::Reported<int>* steps, int total) {
    if (hooks.progressStep) hooks.progressStep->store(0);
    if (steps) steps->store(total);
}

// The image enlarged by the upscaler; empty when stopped.
cv::Mat enlarged(Pipeline& pipeline, const cv::Mat& image, const upscale::UpscalerInfo& upscaler,
                 const RunHooks& hooks, jobs::Reported<int>* steps) {
    // The reading of the moment answers: what is loaded does not grow while
    // the upscaler runs. One that says nothing is taken as no room.
    if (!pipeline.noModelLoaded()
        && (upscaler.vramMb <= 0 || gpu::fits(gpu::readGpuMemory(), upscaler.vramMb) != gpu::Fit::Yes)) {
        pipeline.releaseModels();
        Logger::info("Sharpen: SD model released for the upscaler, loaded again after it");
    }
    hooks.setStage(GenerationStage::Upscaling);
    try {
        return upscaleImage(image, upscaler, {hooks.progressStep, steps}, hooks.stopToken);
    } catch (const Ort::Exception& e) {
        std::rethrow_exception(describeOrtFailure(e, OrtDuring::Sharpen));
    }
}

} // namespace

bool sharpenFile(Pipeline& pipeline, const SharpenRequest& request, const RunHooks& hooks,
                 jobs::Reported<int>* steps) {
    // Read through a stream + imdecode, as the pipeline writes through imencode
    // + a stream: the same path handling on both sides.
    std::vector<uchar> bytes;
    {
        std::ifstream in(request.sourcePath, std::ios::binary);
        if (in) bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    cv::Mat image = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (image.empty())
        throw failure::Error(failure::input("Could not read the image to sharpen: " + request.sourcePath));
    const GenerationParams& params = request.params;
    Logger::info("Sharpen: " + request.sourcePath + " (" + std::to_string(image.cols) + "x"
                 + std::to_string(image.rows) + ")");

    if (params.hires.mode == UpscaleMode::Upscaler) {
        image = enlarged(pipeline, image, params.hires.upscaler, hooks, steps);
        if (image.empty()) return false;
    }
    count(hooks, steps, params.hiresExtraSteps());
    const HiresOnImage made = runHiresOnImage(
        pipeline, {request.prompt, request.negativePrompt, request.outputPath, params, request.modelDir}, image, hooks);
    if (made.image.empty()) return false;

    std::optional<gallery::GenerationRecord> record;
    if (const auto json = gallery::readPngText(bytes, gallery::kRecordKeyword)) record = gallery::recordFromJson(*json);
    if (record) {
        record->hires        = made.hires;
        record->hires.source = std::filesystem::path(request.sourcePath).filename().string();
    }
    saveImage(made.image, request.outputPath, record ? &*record : nullptr, hooks.notes);
    return true;
}

} // namespace sd
