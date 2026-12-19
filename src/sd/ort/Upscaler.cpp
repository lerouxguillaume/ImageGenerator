#include "Upscaler.hpp"
#include "../../failure/Failure.hpp"
#include "SmallModel.hpp"
#include "SdPipeline.hpp"
#include "SdPipelineImage.hpp"
#include "SdTiming.hpp"
#include "../../gallery/ImageFile.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../gallery/RecordNote.hpp"
#include "../../managers/Logger.hpp"

#include <cmath>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace sd {

cv::Mat upscaleImage(const cv::Mat& bgr, const upscale::UpscalerInfo& upscaler,
                     UpscaleProgress progress, std::stop_token stopToken, bool onCpu) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::logic_error("Upscaler: the image is empty or not 8-bit colour");
    namespace fs = std::filesystem;
    // The upscalers are the image engine's now (.safetensors). This run is on
    // ONNX Runtime (a model of an earlier import, the image sharpened): it
    // takes the .onnx file of the same name, when one was left beside. Goes
    // with the ONNX path (roadmap_engine.md, step 8).
    const fs::path modelPath = fs::path(upscaler.path).replace_extension(".onnx");
    if (!fs::exists(modelPath))
        throw failure::Error(failure::input(
            "This run is made by the app's earlier runtime, whose upscaler is the file " + modelPath.filename().string()
                + ", which is not in the upscaler folder.",
            modelPath.string()));

    const auto t0 = Clock::now();
    Logger::info("=== upscale === " + upscaler.name + " (" + upscaler.id + "), image "
                 + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows));

    // ── Session, for this call only ──
    SmallModel model(modelPath, onCpu ? SmallModelDevice::Cpu : SmallModelDevice::GpuIfBuilt, "upscaler");
    Logger::info("Upscaler loaded in " + fmtMs(t0) + " on " + model.deviceName()
                 + (model.fp16Input() ? ", fp16 input" : ", fp32 input"));

    // ── Tiles ──
    const int W = bgr.cols, H = bgr.rows;
    const auto xs = upscale::tileStarts(W, upscaler.tile, upscaler.overlap);
    const auto ys = upscale::tileStarts(H, upscaler.tile, upscaler.overlap);
    const int tileW = std::min(upscaler.tile, W);
    const int tileH = std::min(upscaler.tile, H);
    const int total = static_cast<int>(xs.size() * ys.size());
    if (progress.tilesTotal) progress.tilesTotal->store(total);
    if (progress.tilesDone)  progress.tilesDone->store(0);

    int scale = 0;                 // the model's real scale, known after the first tile
    cv::Mat acc, weight;           // weighted sum (BGR, float) and sum of the weights
    std::vector<float> chw;
    const PixelFormat rgbZeroToOne{};
    int done = 0;

    for (const int y0 : ys) {
        for (const int x0 : xs) {
            if (stopToken.stop_requested()) {
                Logger::info("Upscale cancelled after " + std::to_string(done) + " of "
                             + std::to_string(total) + " tiles");
                return {};
            }
            imageToPlanes(bgr, {x0, y0, tileW, tileH}, rgbZeroToOne, chw);
            const std::vector<SmallTensor> outputs = model.run(chw, {1, 3, tileH, tileW});
            const SmallTensor& tile = outputs.front();
            if (tile.shape.size() != 4 || tile.shape[0] != 1 || tile.shape[1] != 3)
                throw std::runtime_error("Upscaler: unexpected output shape (expected [1, 3, H, W])");
            const int oh = static_cast<int>(tile.shape[2]);
            const int ow = static_cast<int>(tile.shape[3]);
            const std::vector<float>& out = tile.data;
            if (scale == 0) {
                if (ow % tileW != 0 || oh % tileH != 0 || ow / tileW != oh / tileH || ow / tileW < 1)
                    throw std::runtime_error("Upscaler: the output is not a whole multiple of the input");
                scale = ow / tileW;
                if (scale != upscaler.scale)
                    Logger::warn("Upscaler " + upscaler.id + " is described as x"
                                 + std::to_string(upscaler.scale) + " but gives x" + std::to_string(scale));
                acc    = cv::Mat(H * scale, W * scale, CV_32FC3, cv::Scalar(0, 0, 0));
                weight = cv::Mat(H * scale, W * scale, CV_32FC1, cv::Scalar(0));
            } else if (ow != tileW * scale || oh != tileH * scale) {
                throw std::runtime_error("Upscaler: tiles came back in different sizes");
            }

            const auto wx = upscale::blendWeights(ow, upscaler.overlap * scale, x0 > 0, x0 + tileW < W);
            const auto wy = upscale::blendWeights(oh, upscaler.overlap * scale, y0 > 0, y0 + tileH < H);
            const std::size_t oplane = static_cast<std::size_t>(oh) * ow;
            for (int y = 0; y < oh; ++y) {
                auto* arow = acc.ptr<cv::Vec3f>(y0 * scale + y) + static_cast<std::ptrdiff_t>(x0) * scale;
                auto* wrow = weight.ptr<float>(y0 * scale + y) + static_cast<std::ptrdiff_t>(x0) * scale;
                for (int x = 0; x < ow; ++x) {
                    const float w = wy[static_cast<std::size_t>(y)] * wx[static_cast<std::size_t>(x)];
                    const std::size_t i = static_cast<std::size_t>(y) * ow + x;
                    arow[x][0] += out[2 * oplane + i] * w;   // B
                    arow[x][1] += out[oplane + i] * w;       // G
                    arow[x][2] += out[i] * w;                // R
                    wrow[x]    += w;
                }
            }
            ++done;
            if (progress.tilesDone) progress.tilesDone->store(done);
        }
    }

    // ── Normalise and convert to 8-bit ──
    cv::Mat result(acc.rows, acc.cols, CV_8UC3);
    for (int y = 0; y < acc.rows; ++y) {
        const auto* arow = acc.ptr<cv::Vec3f>(y);
        const auto* wrow = weight.ptr<float>(y);
        auto* rrow = result.ptr<cv::Vec3b>(y);
        for (int x = 0; x < acc.cols; ++x)
            for (int c = 0; c < 3; ++c) {
                const float v = std::clamp(arow[x][c] / wrow[x], 0.0f, 1.0f);
                rrow[x][c] = static_cast<uchar>(std::lround(v * 255.0f));
            }
    }
    Logger::info("Upscale done: " + std::to_string(total) + " tiles, the model's x" + std::to_string(scale)
                 + " → " + std::to_string(result.cols) + "x" + std::to_string(result.rows)
                 + " in " + fmtMs(t0));
    return result;
}

bool upscaleFile(Pipeline& pipeline, const std::string& sourcePath, const std::string& outputPath,
                 const upscale::UpscalerInfo& upscaler, int scale,
                 UpscaleProgress progress, std::stop_token stopToken, failure::Notes* notes) {
    // Read through a stream + imdecode, as the pipeline writes through imencode
    // + a stream: the same path handling on both sides.
    std::vector<uchar> bytes;
    {
        std::ifstream in(sourcePath, std::ios::binary);
        if (in) bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const cv::Mat src = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (src.empty())
        throw failure::Error(failure::input("Could not read the image to upscale: " + sourcePath));

    // The SD model goes first. An SDXL generation alone peaks at 11.9 of the
    // 12.3 GB of the card and the upscaler needs up to 2.3 GB more. When the
    // card overflows nothing fails: the memory spills into shared memory and
    // the upscale crawls (5 minutes instead of 9 s, seen once with another
    // program also holding 3.3 GB). The next generation loads the SD model again.
    const bool modelLoaded = !pipeline.noModelLoaded();
    pipeline.releaseModels();
    if (modelLoaded)
        Logger::info("SD model released for the upscale (loaded again by the next generation)");

    // By the image engine, which loads the upscaler for this call only.
    cv::Mat big = upscaleOnEngine(pipeline, src, upscaler, progress, stopToken, /*onCpu=*/false);
    if (big.empty()) return false;   // stopped

    const int modelScale = big.cols / src.cols;
    scale = std::clamp(scale, 1, modelScale);
    if (scale != modelScale) {
        cv::resize(big, big, {src.cols * scale, src.rows * scale}, 0, 0, cv::INTER_AREA);
        // The line above names the model's scale: say what is kept.
        Logger::info("Upscale: reduced to x" + std::to_string(scale) + " as asked, "
                     + std::to_string(big.cols) + "x" + std::to_string(big.rows));
    }

    std::vector<uchar> png;
    if (!cv::imencode(".png", big, png))
        throw std::runtime_error("Could not encode the upscaled image as PNG: " + outputPath);

    // The source's generation data, plus what was done here. Never a reason to
    // lose the image.
    try {
        const auto json = gallery::readPngText(bytes, gallery::kRecordKeyword);
        if (auto record = json ? gallery::recordFromJson(*json) : std::nullopt) {
            record->upscale.enabled   = true;
            record->upscale.model     = upscaler.id;
            record->upscale.modelName = upscaler.name;
            record->upscale.scale     = scale;
            record->upscale.source    = std::filesystem::path(sourcePath).filename().string();
            record->upscale.width     = big.cols;
            record->upscale.height    = big.rows;
            if (!gallery::embedRecord(png, *record))
                gallery::recordNotWritten(outputPath, gallery::kUnexpectedPngLayout, notes);
        }
    } catch (const std::exception& e) {
        gallery::recordNotWritten(outputPath, e.what(), notes);
    }

    gallery::writeImageFile(outputPath, png.data(), png.size()).orThrow();
    Logger::info("Upscaled image saved: " + outputPath + " (x" + std::to_string(scale) + ")");
    return true;
}

} // namespace sd
