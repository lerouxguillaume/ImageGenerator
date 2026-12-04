#include "Upscaler.hpp"
#include "SdPipeline.hpp"
#include "SdUtils.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../managers/Logger.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <onnxruntime_cxx_api.h>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace sd {

namespace {

// One tile through the model. `chw` is RGB, 0 to 1, [3, h, w]. Returns the
// output as float, and its height and width.
std::vector<float> runTile(Ort::Session& session, const Ort::MemoryInfo& mem,
                           const char* inName, const char* outName, bool fp16In,
                           std::vector<float>& chw, int h, int w, int& outH, int& outW) {
    const std::array<int64_t, 4> shape{1, 3, h, w};
    std::vector<Ort::Float16_t> half;
    Ort::Value input{nullptr};
    if (fp16In) {
        half  = toFp16(chw);
        input = Ort::Value::CreateTensor<Ort::Float16_t>(mem, half.data(), half.size(),
                                                         shape.data(), shape.size());
    } else {
        input = Ort::Value::CreateTensor<float>(mem, chw.data(), chw.size(),
                                                shape.data(), shape.size());
    }
    auto outputs = session.Run(Ort::RunOptions{nullptr}, &inName, &input, 1, &outName, 1);

    const auto info  = outputs.front().GetTensorTypeAndShapeInfo();
    const auto oshape = info.GetShape();
    if (oshape.size() != 4 || oshape[0] != 1 || oshape[1] != 3)
        throw std::runtime_error("Upscaler: unexpected output shape (expected [1, 3, H, W])");
    outH = static_cast<int>(oshape[2]);
    outW = static_cast<int>(oshape[3]);
    const std::size_t count = info.GetElementCount();
    std::vector<float> out(count);
    if (info.GetElementType() == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
        const auto* raw = outputs.front().GetTensorData<Ort::Float16_t>();
        for (std::size_t i = 0; i < count; ++i) out[i] = static_cast<float>(raw[i]);
    } else {
        const auto* raw = outputs.front().GetTensorData<float>();
        std::copy(raw, raw + count, out.begin());
    }
    return out;
}

} // namespace

cv::Mat upscaleImage(const cv::Mat& bgr, const upscale::UpscalerInfo& upscaler,
                     UpscaleProgress progress, std::stop_token stopToken, bool onCpu) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::runtime_error("Upscaler: the image is empty or not 8-bit colour");
    namespace fs = std::filesystem;
    const fs::path modelPath(upscaler.path);
    if (!fs::exists(modelPath))
        throw std::runtime_error("Upscaler model not found: " + upscaler.path);

    const auto t0 = Clock::now();
    Logger::info("=== upscale === " + upscaler.name + " (" + upscaler.id + "), image "
                 + std::to_string(bgr.cols) + "x" + std::to_string(bgr.rows));

    // ── Session, for this call only ──
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "upscaler");
    Ort::SessionOptions opts;
    opts.SetIntraOpNumThreads(static_cast<int>(std::max(1u, std::thread::hardware_concurrency())));
    std::string device = "CPU";
#if defined(USE_CUDA)
    if (!onCpu) try {
        OrtCUDAProviderOptions cuda;
        // The default exhaustive search tries every convolution algorithm and
        // takes whatever workspace it likes; the SD model may still hold most of
        // the card.
        cuda.cudnn_conv_algo_search = OrtCudnnConvAlgoSearchHeuristic;
        opts.AppendExecutionProvider_CUDA(cuda);
        device = "CUDA";
    } catch (const Ort::Exception& e) {
        Logger::info(std::string("Upscaler: CUDA EP unavailable, using the CPU: ") + e.what());
    }
#else
    (void)onCpu;
#endif
    // DirectML builds: CPU for now (not tried on DML).
    Ort::Session session(env, modelPath.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    const auto inNameOwned  = session.GetInputNameAllocated(0, alloc);
    const auto outNameOwned = session.GetOutputNameAllocated(0, alloc);
    const bool fp16In = session.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetElementType()
                        == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
    const Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    Logger::info("Upscaler loaded in " + fmtMs(t0) + " on " + device
                 + (fp16In ? ", fp16 input" : ", fp32 input"));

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
    std::vector<float> chw(static_cast<std::size_t>(3) * tileH * tileW);
    int done = 0;

    for (const int y0 : ys) {
        for (const int x0 : xs) {
            if (stopToken.stop_requested()) {
                Logger::info("Upscale cancelled after " + std::to_string(done) + " of "
                             + std::to_string(total) + " tiles");
                return {};
            }
            // BGR 8-bit → RGB float CHW, 0 to 1.
            const std::size_t plane = static_cast<std::size_t>(tileH) * tileW;
            for (int y = 0; y < tileH; ++y) {
                const auto* row = bgr.ptr<cv::Vec3b>(y0 + y) + x0;
                for (int x = 0; x < tileW; ++x) {
                    const std::size_t i = static_cast<std::size_t>(y) * tileW + x;
                    chw[i]             = static_cast<float>(row[x][2]) / 255.0f;
                    chw[plane + i]     = static_cast<float>(row[x][1]) / 255.0f;
                    chw[2 * plane + i] = static_cast<float>(row[x][0]) / 255.0f;
                }
            }

            int oh = 0, ow = 0;
            const std::vector<float> out = runTile(session, mem, inNameOwned.get(), outNameOwned.get(),
                                                   fp16In, chw, tileH, tileW, oh, ow);
            if (scale == 0) {
                if (ow % tileW != 0 || oh % tileH != 0 || ow / tileW != oh / tileH || ow / tileW < 1)
                    throw std::runtime_error("Upscaler: the output is not a whole multiple of the input");
                scale = ow / tileW;
                if (scale != upscaler.scale)
                    Logger::info("[WARN] Upscaler " + upscaler.id + " is described as x"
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
                auto* arow = acc.ptr<cv::Vec3f>(y0 * scale + y) + x0 * scale;
                auto* wrow = weight.ptr<float>(y0 * scale + y) + x0 * scale;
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
                rrow[x][c] = static_cast<uchar>(v * 255.0f + 0.5f);
            }
    }
    Logger::info("Upscale done: " + std::to_string(total) + " tiles, x" + std::to_string(scale)
                 + " → " + std::to_string(result.cols) + "x" + std::to_string(result.rows)
                 + " in " + fmtMs(t0));
    return result;
}

bool upscaleFile(const std::string& sourcePath, const std::string& outputPath,
                 const upscale::UpscalerInfo& upscaler, int scale,
                 UpscaleProgress progress, std::stop_token stopToken) {
    // Read through a stream + imdecode, as the pipeline writes through imencode
    // + a stream: the same path handling on both sides.
    std::vector<uchar> bytes;
    {
        std::ifstream in(sourcePath, std::ios::binary);
        if (in) bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    const cv::Mat src = bytes.empty() ? cv::Mat() : cv::imdecode(bytes, cv::IMREAD_COLOR);
    if (src.empty())
        throw std::runtime_error("Could not read the image to upscale: " + sourcePath);

    // The SD model goes first. An SDXL generation alone peaks at 11.9 of the
    // 12.3 GB of the card and the upscaler needs up to 2.3 GB more. When the
    // card overflows nothing fails: the memory spills into shared memory and
    // the upscale crawls (5 minutes instead of 9 s, seen once with another
    // program also holding 3.3 GB). The next generation loads the SD model again.
    const bool modelLoaded = !noModelLoaded();
    releaseLoadedModels();
    if (modelLoaded)
        Logger::info("SD model released for the upscale (loaded again by the next generation)");

    cv::Mat big = upscaleImage(src, upscaler, progress, stopToken);
    if (big.empty()) return false;   // stopped

    const int modelScale = big.cols / src.cols;
    scale = std::clamp(scale, 1, modelScale);
    if (scale != modelScale)
        cv::resize(big, big, {src.cols * scale, src.rows * scale}, 0, 0, cv::INTER_AREA);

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
                Logger::info("[WARN] Generation data not written: unexpected PNG layout: " + outputPath);
        }
    } catch (const std::exception& e) {
        Logger::info("[WARN] Generation data not written (" + std::string(e.what()) + "): " + outputPath);
    }

    std::ofstream out(outputPath, std::ios::binary);
    out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    out.flush();
    if (!out)
        throw std::runtime_error("Could not write the image file (check the output "
                                 "directory and free disk space): " + outputPath);
    Logger::info("Upscaled image saved: " + outputPath + " (x" + std::to_string(scale) + ")");
    return true;
}

} // namespace sd
