#include "Detailer.hpp"
#include "../../failure/Failure.hpp"

#include "PoseDetector.hpp"
#include "../core/SdModelConfig.hpp"
#include "SdPipelineImage.hpp"
#include "../../gallery/ImageFile.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../gallery/RecordNote.hpp"
#include "../../inpaint/InpaintMask.hpp"
#include "../../managers/Logger.hpp"
#include "../../region/RegionPlan.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace sd {

namespace {

std::string describe(const detail::Region& r) {
    return std::string(detail::kindName(r.kind)) + " "
         + std::to_string(std::lround(r.box.x1 - r.box.x0)) + "x" + std::to_string(std::lround(r.box.y1 - r.box.y0))
         + " at (" + std::to_string(std::lround(r.box.x0)) + ", " + std::to_string(std::lround(r.box.y0)) + ")";
}

cv::Rect rectOf(const detail::Area& a) { return {a.left, a.top, a.width, a.height}; }

// What the detector saw, drawn on the image: boxes in green (redrawn) or
// orange (left as they are), the area of each in white.
void writeBoxes(const cv::Mat& image, const std::vector<detail::Region>& regions,
                int runW, int runH, const std::string& path) {
    cv::Mat drawn = image.clone();
    const int thick = std::max(1, std::min(image.cols, image.rows) / 400);
    for (const detail::Region& r : regions) {
        const detail::Area area = detail::areaAround(r.box, image.cols, image.rows, runW, runH);
        const bool redrawn = detail::gains(area, runW, runH);
        cv::rectangle(drawn, rectOf(area), {255, 255, 255}, thick);
        cv::rectangle(drawn,
                      cv::Point(static_cast<int>(r.box.x0), static_cast<int>(r.box.y0)),
                      cv::Point(static_cast<int>(r.box.x1), static_cast<int>(r.box.y1)),
                      redrawn ? cv::Scalar(0, 220, 0) : cv::Scalar(0, 140, 255), thick);
    }
    if (!cv::imwrite(path, drawn))
        throw std::runtime_error("Could not write the image of the boxes: " + path);
}

} // namespace

DetailOutcome detailFile(Pipeline& pipeline, const DetailRequest& request, const RunHooks& callerHooks,
                         DetailProgress progress) {
    // A redraw is the first and only image of its run: the pipeline must not
    // write that "1" over the number of the region.
    RunHooks hooks = callerHooks;
    hooks.currentImage = nullptr;
    // Read through a stream + imdecode, as the pipeline writes through imencode
    // + a stream: the same path handling on both sides.
    std::vector<uchar> bytes;
    {
        std::ifstream in(request.sourcePath, std::ios::binary);
        if (in) bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const cv::Mat src = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (src.empty())
        throw failure::Error(failure::input("Could not read the image to detail: " + request.sourcePath));

    // The model's own size is the size of every redraw, and a model that cannot
    // read an image back is refused before the detector runs.
    const ModelConfig cfg = loadModelConfig(request.modelDir).orThrow();
    if (!cfg.vaeEncoderAvailable)
        throw failure::Error(failure::input("This model cannot redraw an image: it has no VAE encoder. "
                                 "Re-import the model."));
    const int runW = cfg.image_w, runH = cfg.image_h;

    DetailOutcome outcome;
    hooks.setStage(GenerationStage::DetectingFaces);
    const detect::Pose pose = detectPose(src, request.detector, hooks.stopToken);
    if (hooks.cancelled()) { outcome.stopped = true; return outcome; }

    const std::vector<detail::Region> regions = detail::regionsOf(pose, src.cols, src.rows, request.what);
    for (const detail::Region& r : regions) (r.kind == detail::Kind::Hand ? outcome.hands : outcome.faces)++;
    Logger::info("Detail: " + std::to_string(pose.people.size())
                 + (pose.personFound ? " person(s)" : " person (none found, the whole image read as one)")
                 + ", " + std::to_string(outcome.faces) + " face(s), " + std::to_string(outcome.hands)
                 + " hand(s) in " + request.sourcePath);
    if (!request.boxesPath.empty()) writeBoxes(src, regions, runW, runH, request.boxesPath);
    if (request.boxesOnly && !request.boxesPath.empty()) {
        for (const detail::Region& r : regions) {
            const detail::Area area = detail::areaAround(r.box, src.cols, src.rows, runW, runH);
            Logger::info("Detail: " + describe(r) + ", score " + std::to_string(r.box.score) + ", area "
                         + std::to_string(area.width) + "x" + std::to_string(area.height)
                         + (detail::gains(area, runW, runH) ? " (would be redrawn)" : " (large enough already)"));
        }
        return outcome;
    }

    GenerationParams params = request.params;
    params.initImagePath = request.sourcePath;   // not opened: what makes the run an Edit
    params.maskPath.clear();
    params.maskGrey.clear();
    params.maskFill      = MaskFill::Original;
    params.maskFeather   = -1;
    params.extend        = {};
    params.strength      = std::clamp(request.strength, 0.05f, 1.0f);
    params.width         = runW;
    params.height        = runH;
    params.numImages     = 1;
    params.hires         = {};
    params.control       = {};
    // A prompt per region: each redraw is one run with the text of the region
    // its face is in, not a run per region.
    const std::vector<region::Region> imageRegions = std::move(params.regions);
    params.regions.clear();
    params.regionBase    = 0.0f;
    params.source.reset();                       // the redraws write no file and no data

    // How many will be redrawn, for the progress shown.
    int planned = 0;
    for (const detail::Region& r : regions)
        if (planned < request.maxRegions
            && detail::gains(detail::areaAround(r.box, src.cols, src.rows, runW, runH), runW, runH))
            ++planned;
    if (progress.stepTotal)   progress.stepTotal->store(params.baseSteps());
    if (progress.regionTotal) progress.regionTotal->store(planned);

    cv::Mat result = src.clone();
    int done = 0;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        const detail::Region& region = regions[i];
        if (done >= request.maxRegions) {
            Logger::info("Detail: " + describe(region) + " left as it is (no more than "
                         + std::to_string(request.maxRegions) + " regions per image)");
            continue;
        }
        const detail::Area area = detail::areaAround(region.box, src.cols, src.rows, runW, runH);
        if (!detail::gains(area, runW, runH)) {
            Logger::info("Detail: " + describe(region) + " left as it is (its area of "
                         + std::to_string(area.width) + "x" + std::to_string(area.height)
                         + " already has the model's pixels)");
            continue;
        }
        Logger::info("Detail: " + describe(region) + ", score " + std::to_string(region.box.score)
                     + ": area " + std::to_string(area.width) + "x" + std::to_string(area.height)
                     + " redrawn at " + std::to_string(runW) + "x" + std::to_string(runH));

        if (progress.region) progress.region->store(done + 1);
        // The area as the image stands now: a region redrawn earlier is seen as
        // redrawn by the next one that overlaps it.
        const cv::Mat before = result(rectOf(area)).clone();
        cv::Mat enlarged;
        cv::resize(before, enlarged, {runW, runH}, 0, 0, cv::INTER_CUBIC);
        std::vector<std::uint8_t> runMask = detail::areaMask(region.box, area, runW, runH);
        const cv::Mat maskMat(runH, runW, CV_8UC1, runMask.data());

        params.seed = request.params.seed >= 0 ? request.params.seed + static_cast<std::int64_t>(i) : -1;
        const float centreX = (region.box.x0 + region.box.x1) * 0.5f / static_cast<float>(src.cols);
        const float centreY = (region.box.y0 + region.box.y1) * 0.5f / static_cast<float>(src.rows);
        const region::Region* own = region::regionAt(imageRegions, centreX, centreY);
        const std::string prompt = own ? region::textOf(request.prompt, *own) : request.prompt;
        if (own) Logger::info("Detail: " + describe(region) + " is in the region " + region::place(*own)
                              + ": redrawn with its text");
        const cv::Mat redrawn = runPipelineOnImage(
            pipeline,
            {.prompt = prompt, .negativePrompt = request.negativePrompt, .outputPath = {}, .params = params,
             .modelDir = request.modelDir},
            enlarged, maskMat, hooks);
        if (redrawn.empty()) { outcome.stopped = true; return outcome; }

        // Back at the area's size, and laid over what was there through the
        // same mask with its soft edge: outside it the pixels are untouched.
        cv::Mat small;
        cv::resize(redrawn, small, {area.width, area.height}, 0, 0, cv::INTER_AREA);
        if (!small.isContinuous()) small = small.clone();
        const std::vector<std::uint8_t> grey = detail::areaMask(region.box, area, area.width, area.height);
        const std::vector<float> feathered = inpaint::feather(
            inpaint::fromGrey(grey.data(), area.width, area.height), area.width, area.height,
            inpaint::featherRadius(area.width, area.height));
        inpaint::pasteBack(small.data, before.data, feathered, area.width, area.height, small.channels());
        small.copyTo(result(rectOf(area)));

        ++done;
        (region.kind == detail::Kind::Hand ? outcome.handsRedrawn : outcome.facesRedrawn)++;
    }

    if (done == 0) {
        Logger::info("Detail: nothing redrawn, no file written");
        return outcome;
    }

    std::vector<uchar> png;
    if (!cv::imencode(".png", result, png))
        throw std::runtime_error("Could not encode the detailed image as PNG: " + request.outputPath);
    // The source's generation data, plus what was done here. Never a reason to
    // lose the image.
    try {
        const auto json = gallery::readPngText(bytes, gallery::kRecordKeyword);
        if (auto record = json ? gallery::recordFromJson(*json) : std::nullopt) {
            record->detail.enabled  = true;
            record->detail.source   = std::filesystem::path(request.sourcePath).filename().string();
            record->detail.detector = request.detector.id;
            record->detail.strength = params.strength;
            record->detail.faces    = outcome.facesRedrawn;
            record->detail.hands    = outcome.handsRedrawn;
            if (!gallery::embedRecord(png, *record))
                gallery::recordNotWritten(request.outputPath, gallery::kUnexpectedPngLayout, hooks.notes);
        }
    } catch (const std::exception& e) {
        gallery::recordNotWritten(request.outputPath, e.what(), hooks.notes);
    }

    const std::filesystem::path outPath(request.outputPath);
    if (outPath.has_parent_path()) std::filesystem::create_directories(outPath.parent_path());
    gallery::writeImageFile(outPath, png.data(), png.size()).orThrow();
    Logger::info("Detailed image saved: " + request.outputPath + " (" + std::to_string(outcome.facesRedrawn)
                 + " face(s), " + std::to_string(outcome.handsRedrawn) + " hand(s) redrawn)");
    return outcome;
}

} // namespace sd
