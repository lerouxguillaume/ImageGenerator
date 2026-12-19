#include "EngineRun.hpp"

#include "../ort/SdLoader.hpp"
#include "../ort/SdRunOutput.hpp"
#include "../ort/SdRunSources.hpp"
#include "../ort/SdTiming.hpp"
#include "../core/SdNoise.hpp"
#include "../ort/SdHires.hpp"
#include "../../sampling/SdScheduler.hpp"
#include "../../engine/EngineJob.hpp"
#include "../../engine/EngineStatus.hpp"
#include "../../failure/Failure.hpp"
#include "../../gallery/OutputGallery.hpp"
#include "../../managers/Logger.hpp"
#include "../../prompt/PromptChunks.hpp"
#include "../../sheet/ContactSheet.hpp"

#include <atomic>
#include <exception>
#include <fstream>
#include <opencv2/imgproc.hpp>
#include <optional>
#include <stop_token>
#include <string>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace sd {

namespace {

namespace fs = std::filesystem;

// The files of one run, the noise in and the pixels out: a folder of its own
// under the system's temporary folder, gone with the run whatever its ending.
class RunFolder {
public:
    RunFolder() {
        static std::atomic<int> runs{0};
#ifdef _WIN32
        const int pid = _getpid();
#else
        const int pid = static_cast<int>(getpid());
#endif
        dir_ = fs::temp_directory_path()
               / ("image_generator_run_" + std::to_string(pid) + "_" + std::to_string(++runs));
        fs::create_directories(dir_);
    }
    ~RunFolder() {
        std::error_code ec;
        fs::remove_all(dir_, ec);
    }
    RunFolder(const RunFolder&)            = delete;
    RunFolder& operator=(const RunFolder&) = delete;

    const fs::path& dir() const { return dir_; }

private:
    fs::path dir_;
};

void writeNoise(const fs::path& file, const std::vector<float>& noise) {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    // float32 as the processor holds it: little-endian on every system the app runs on.
    out.write(reinterpret_cast<const char*>(noise.data()),
              static_cast<std::streamsize>(noise.size() * sizeof(float)));
    out.close();
    if (!out) throw failure::Error(failure::other("The run's temporary files could not be written.", file.string()));
}

// An Edit's source as the engine reads it: stretched to the size of the run
// as the ONNX path's encodeImage() stretches it, 8-bit RGB, row by row.
void writeSource(const fs::path& file, const cv::Mat& bgr, int width, int height) {
    cv::Mat rgb;
    cv::resize(bgr, rgb, {width, height}, 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(rgb, rgb, cv::COLOR_BGR2RGB);
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    for (int y = 0; y < rgb.rows; ++y)
        out.write(reinterpret_cast<const char*>(rgb.ptr<std::uint8_t>(y)), static_cast<std::streamsize>(rgb.cols) * 3);
    out.close();
    if (!out) throw failure::Error(failure::other("The run's temporary files could not be written.", file.string()));
}

// The engine's pixels (8-bit RGB, row by row) as the image the app saves.
cv::Mat readPixels(const fs::path& file, int width, int height) {
    const std::size_t count = static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 3;
    std::vector<char> bytes(count);
    std::ifstream     in(file, std::ios::binary);
    in.read(bytes.data(), static_cast<std::streamsize>(count));
    if (!in || in.gcount() != static_cast<std::streamsize>(count) || in.peek() != std::ifstream::traits_type::eof())
        throw failure::Error(failure::other("The image engine's image could not be read.",
                                            file.string() + ": not " + std::to_string(width) + "x"
                                                + std::to_string(height) + " pixels"));
    const cv::Mat rgb(height, width, CV_8UC3, bytes.data());
    cv::Mat       bgr;
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    return bgr;
}

std::optional<GenerationStage> stageOf(const std::string& stage) {
    if (stage == engine::kStageLoading) return GenerationStage::LoadingModel;
    // The LoRAs are fused into the model's weights: a part of its load, as on
    // the ONNX path, where the merge is made while the model loads.
    if (stage == engine::kStageApplyingLoras) return GenerationStage::LoadingModel;
    if (stage == engine::kStageEncodingText) return GenerationStage::EncodingText;
    if (stage == engine::kStageEncodingImage) return GenerationStage::EncodingImage;
    if (stage == engine::kStageDenoising) return GenerationStage::Denoising;
    if (stage == engine::kStageHiresUpscaling) return GenerationStage::HiresUpscaling;
    if (stage == engine::kStageHiresDenoising) return GenerationStage::HiresDenoising;
    if (stage == engine::kStageDecoding) return GenerationStage::DecodingImage;
    return std::nullopt;   // one this app does not know: the bar stays where it is
}

void reportCut(const char* which, const prompt_chunks::Plan& p) {
    if (p.dropped > 0)
        Logger::info(std::string(which) + " is " + std::to_string(p.tokens) + " tokens: "
                     + std::to_string(p.chunks.size()) + " chunks are read, the last " + std::to_string(p.dropped)
                     + " are ignored");
    else if (p.chunks.size() > 1)
        Logger::info(std::string(which) + " is " + std::to_string(p.tokens) + " tokens: "
                     + std::to_string(p.chunks.size()) + " chunks");
}

} // namespace

bool EngineSide::holdsModel() const {
    return client && mayHoldModel && client->state() != engine::State::Stopped
           && client->state() != engine::State::Unusable;
}

void EngineSide::releaseModel() {
    if (!holdsModel()) {
        mayHoldModel = false;
        return;
    }
    const auto released = client->release();
    mayHoldModel = false;
    if (released)
        Logger::info("Engine: model released; the card has " + std::to_string(released.value().freeMb) + " of "
                     + std::to_string(released.value().totalMb) + " MB free, the engine keeps "
                     + std::to_string(released.value().reservedMb) + " MB");
    else
        Logger::warn("Engine: the model could not be released: " + released.failure().userText);
}

namespace {

// What stops the engine from being asked, said before anything is written
// for it: its packages being changed, or not installed.
void requireStartable(const EngineSide& side) {
    if (side.paused) throw failure::Error(failure::input(engine::kWhyPaused));
    std::error_code ec;
    if (!side.python.empty() && !fs::exists(side.python, ec))
        throw failure::Error(failure::input(
            "The image engine needs the app's Python packages, which are not installed. Importing a model "
            "installs them.",
            side.python.string() + " is not there"));
}

} // namespace

cv::Mat upscaleThroughEngine(EngineSide& side, const cv::Mat& bgr, const upscale::UpscalerInfo& upscaler,
                             const UpscaleProgress& progress, std::stop_token stopToken, bool onCpu) {
    if (bgr.empty() || bgr.type() != CV_8UC3)
        throw std::logic_error("Upscaler: the image is empty or not 8-bit colour");
    if (!side.client)
        throw failure::Error(failure::input("An upscaler is run by the image engine, which this program does not start."));
    {
        std::error_code ec;
        if (!fs::exists(upscaler.path, ec))
            throw failure::Error(failure::input("Upscaler model not found: " + upscaler.path));
    }
    requireStartable(side);

    const auto t0 = Clock::now();
    Logger::info("=== upscale === " + upscaler.name + " (" + upscaler.id + "), image " + std::to_string(bgr.cols) + "x"
                 + std::to_string(bgr.rows) + (onCpu ? ", on the CPU" : ""));
    const RunFolder         folder;
    engine::UpscaleRequest  request = engine::upscaleOf(upscaler, bgr.cols, bgr.rows, onCpu);
    const fs::path          input   = folder.dir() / "image.rgb";
    writeSource(input, bgr, bgr.cols, bgr.rows);
    request.input  = input.string();
    request.output = (folder.dir() / "upscaled.rgb").string();

    const int total = static_cast<int>(request.plan.xs.size() * request.plan.ys.size());
    if (progress.tilesTotal) progress.tilesTotal->store(total);
    if (progress.tilesDone) progress.tilesDone->store(0);
    int            width = 0, height = 0;
    engine::Events events;
    events.tile = [&](const engine::Tile& tile) {
        if (progress.tilesDone) progress.tilesDone->store(tile.tile);
    };
    events.image = [&](const engine::ImageWritten& written) {
        width  = written.width;
        height = written.height;
    };
    const failure::Result<engine::Done> done = side.client->upscale(request, events, std::move(stopToken));
    if (!done) throw failure::Error(done.failure());
    if (done.value().stopped) {
        Logger::info("Upscale cancelled");
        return {};
    }
    // The engine holds the upscaler to the scale the plan was made for.
    if (width != bgr.cols * request.plan.scale || height != bgr.rows * request.plan.scale)
        throw failure::Error(failure::other("The image engine's upscaled image could not be read.",
                                            std::to_string(width) + "x" + std::to_string(height) + " for x"
                                                + std::to_string(request.plan.scale)));
    cv::Mat result = readPixels(fs::path(request.output), width, height);
    Logger::info("Upscale done: " + std::to_string(total) + " tiles, x" + std::to_string(request.plan.scale) + " → "
                 + std::to_string(result.cols) + "x" + std::to_string(result.rows) + " in " + fmtMs(t0));
    return result;
}

bool runThroughEngine(EngineSide& side, const RunRequest& request, const RunHooks& hooks, ModelConfig cfg) {
    const GenerationParams& params = request.params;
    const auto              tTotal = Clock::now();

    if (!side.client)
        throw failure::Error(failure::input("This model is run by the image engine, which this program does not start."));
    // What the engine does not make yet, before anything is started or loaded.
    if (const std::string why = engine::whyNotYet(params); !why.empty()) throw failure::Error(failure::input(why));
    // A LoRA whose file is not there, said before the engine is asked.
    requireLoraFiles(params.loras);

    // An Edit's source, read before anything is started: a file that cannot be
    // read is said here, and the size of the run is taken from it as on the
    // ONNX path. A mask or an extension was refused above.
    const SourceImages sources = readSourceImages(params, nullptr);
    const bool         edit    = !sources.init.empty();
    applyRequestedSize(cfg, params, sources.init, false);
    const int steps  = std::max(params.numSteps, 1);
    const int images = std::max(params.numImages, 1);
    // The second pass, planned as the ONNX path plans it (its size, why it is
    // not run when it was asked). Its noise levels are the engine's to build.
    const HiresPlan hires = planHires(params, cfg, cfg.vaeEncoderAvailable, /*inpaintOn=*/false,
                                      buildAlphasCumprod(cfg.T, cfg.beta_start, cfg.beta_end));
    // The size of the image that comes back.
    const int outW = hires.on ? hires.latentW * 8 : cfg.image_w;
    const int outH = hires.on ? hires.latentH * 8 : cfg.image_h;
    Logger::info("Steps: " + std::to_string(steps) + "  guidance: " + std::to_string(params.guidanceScale)
                 + "  images: " + std::to_string(images) + "  latent: " + std::to_string(cfg.image_w / 8) + "x"
                 + std::to_string(cfg.image_h / 8));
    Logger::info("Prompt: " + request.prompt);
    Logger::info("Neg:    " + request.negativePrompt);

    // The two prompts cut as the ONNX path cuts them, with the same number of chunks.
    prompt_chunks::Plan prompt   = prompt_chunks::plan(clipTokenizer(), request.prompt);
    prompt_chunks::Plan negative = prompt_chunks::plan(clipTokenizer(), request.negativePrompt);
    reportCut("Prompt", prompt);
    reportCut("Negative prompt", negative);
    const std::size_t chunks = std::max(prompt.chunks.size(), negative.chunks.size());
    prompt_chunks::padTo(prompt, chunks);
    prompt_chunks::padTo(negative, chunks);

    // The upscaler of the second pass: a file that is not there is said before
    // the engine is asked, as the Upscale action says it.
    if (hires.on && std::string_view(hiresModeName(params.hires.mode, cfg.vaeEncoderAvailable)) == engine::kHiresUpscaler) {
        std::error_code ec;
        if (!fs::exists(params.hires.upscaler.path, ec))
            throw failure::Error(failure::input("Upscaler model not found: " + params.hires.upscaler.path));
    }
    requireStartable(side);
    if (hooks.cancelled()) {
        Logger::info("=== Pipeline cancelled before the engine was asked ===");
        return false;
    }

    // Each image: its seed (as the ONNX path resolves it), its noise in a
    // file, where its pixels come back, where it is saved.
    const RunFolder           folder;
    std::vector<std::int64_t> seeds;
    std::vector<std::string>  outPaths;
    engine::Job job = engine::jobOf(request.modelDir, params, cfg.image_w, cfg.image_h, steps, prompt, negative,
                                    cfg.type == ModelType::SDXL);
    // An Edit: its noise is the seed's and the source's together, as the ONNX
    // path's (sd::editNoiseSeed has why). At full strength the run starts at
    // its first step, from that noise alone: the source is not sent.
    std::uint64_t sourceMark = 0;
    if (edit) {
        sourceMark = imageMark(sources.init.cols, sources.init.rows, sources.init.cols * sources.init.elemSize(),
                               [&sources](int y) { return sources.init.ptr<std::uint8_t>(y); });
        Logger::info("img2img: strength=" + std::to_string(std::max(0.0f, std::min(params.strength, 1.0f)))
                     + "  startStep=" + std::to_string(job.startStep) + "/" + std::to_string(steps));
        if (job.startStep > 0) {
            const fs::path source = folder.dir() / "source.rgb";
            writeSource(source, sources.init, cfg.image_w, cfg.image_h);
            job.source = source.string();
        }
    }
    job.preview = hooks.preview != nullptr;
    if (hires.on) {
        const std::string_view     mode = hiresModeName(params.hires.mode, cfg.vaeEncoderAvailable);
        const imagesize::Size      base{cfg.image_w, cfg.image_h}, pass{outW, outH};
        const DenoiseSchedule&     s = hires.schedule;
        // With an upscaler: it stays beside the loaded model, on the card or
        // not as the caller settled (upscalerOnCpu), as on the ONNX path.
        job.hires = mode == engine::kHiresUpscaler
                        ? engine::hiresOf(params.hires.upscaler, params.hires.upscalerOnCpu, base, pass, s.steps,
                                          s.startStep)
                        : engine::hiresOf(mode == engine::kHiresLatent, base, pass, s.steps, s.startStep);
    }
    for (int i = 0; i < images; ++i) {
        const std::int64_t seed = params.seed >= 0 ? params.seed + i : randomSeed();
        seeds.push_back(seed);
        outPaths.push_back(gallery::batchImagePath(request.outputPath, i + 1, images));
        const fs::path noise = folder.dir() / (std::to_string(i + 1) + ".noise");
        writeNoise(noise, engine::noiseOf(edit ? editNoiseSeed(seed, sourceMark) : seed, cfg.image_w, cfg.image_h,
                                          params.sampler, steps - job.startStep));
        job.images.push_back({seed, noise.string(), (folder.dir() / (std::to_string(i + 1) + ".rgb")).string(), {}});
        if (hires.on) {
            // Its own stream of the image's seed, as the ONNX path's second pass.
            const fs::path second = folder.dir() / (std::to_string(i + 1) + ".hires.noise");
            writeNoise(second, engine::noiseOf(hiresNoiseSeed(seed), outW, outH, params.sampler,
                                               hires.schedule.steps - hires.schedule.startStep));
            job.images.back().hiresNoise = second.string();
        }
        Logger::info("Image " + std::to_string(i + 1) + "/" + std::to_string(images) + ": seed " + std::to_string(seed));
    }

    // The engine's messages, on this thread. A failure of the app's own while
    // one is dealt with (an image that cannot be saved) stops the job and is
    // thrown once the engine has answered: nothing is thrown through the client.
    std::stop_source                stop;
    const std::stop_callback        onStop(hooks.stopToken, [&stop] { stop.request_stop(); });
    std::exception_ptr              ownFailure;
    std::vector<SkippedImage>       skipped;
    std::vector<std::string>        saved;
    int                             imageInHand = 0;
    const auto validImage = [&](int image) { return image >= 1 && image <= images; };

    engine::Events events;
    events.stage = [&](const engine::Stage& s) {
        if (const auto stage = stageOf(s.stage)) hooks.setStage(*stage);
    };
    events.step = [&](const engine::Step& s) {
        if (s.image != imageInHand) {
            imageInHand = s.image;
            hooks.startImage(s.image);
        }
        // The image forming: the engine's estimate of this step, drawn by the
        // app's own rule (it comes only when the job asked for it).
        if (!s.latent.empty()) hooks.showEstimate(s.latent, s.latentWidth, s.latentHeight, cfg.type);
        hooks.stepDone();
    };
    events.image = [&](const engine::ImageWritten& written) {
        if (ownFailure || !validImage(written.image)) return;
        const std::size_t i = static_cast<std::size_t>(written.image - 1);
        try {
            const cv::Mat img = readPixels(fs::path(job.images[i].output), outW, outH);
            const auto record = buildRecord(params, cfg, request.prompt, request.negativePrompt, seeds[i], steps,
                                            hires, cfg.vaeEncoderAvailable, edit, false, params.control.image,
                                            outpaint::Sides{}, {}, 0.0f);
            saveImage(img, outPaths[i], record ? &*record : nullptr, hooks.notes);
            saved.push_back(outPaths[i]);
            std::error_code ec;
            fs::remove(job.images[i].output, ec);
            fs::remove(job.images[i].noise, ec);
            if (!job.images[i].hiresNoise.empty()) fs::remove(job.images[i].hiresNoise, ec);
        } catch (...) {
            ownFailure = std::current_exception();
            stop.request_stop();
        }
    };
    events.skipped = [&](const engine::Skipped& s) {
        if (!validImage(s.image)) return;
        const std::int64_t seed = seeds[static_cast<std::size_t>(s.image - 1)];
        Logger::error("Image " + std::to_string(s.image) + "/" + std::to_string(images) + " (seed "
                      + std::to_string(seed) + ") skipped: " + s.message);
        skipped.push_back({s.image, seed, s.message, s.part == "unet"});
    };

    // Until the engine says where it is: its start, then the model.
    hooks.setStage(GenerationStage::LoadingModel);
    hooks.startImage(1);
    imageInHand       = 1;
    side.mayHoldModel = true;
    const failure::Result<engine::Done> done = side.client->run(job, events, stop.get_token());

    if (ownFailure) std::rethrow_exception(ownFailure);
    if (!done) {
        // The engine let its model go itself when the card was full; one that
        // ended holds nothing (holdsModel reads its state).
        if (done.failure().kind == failure::Kind::CardFull) side.mayHoldModel = false;
        throw failure::Error(done.failure());
    }

    const int  through      = static_cast<int>(saved.size() + skipped.size());
    const bool stoppedShort = done.value().stopped && through < images;
    // The images of a batch side by side in one more file. Never a reason to
    // fail a run whose images are saved.
    if (params.contactSheet && saved.size() >= 2 && !stoppedShort) {
        const std::string sheetPath = sheet::batchSheetPath(request.outputPath);
        try {
            sheet::writeSheet(saved, sheetPath);
            Logger::info("Contact sheet: " + sheetPath);
        } catch (const std::exception& e) {
            Logger::error(std::string("Contact sheet not written: ") + e.what());
        }
    }
    Logger::info(stoppedShort ? "=== Pipeline cancelled after " + fmtMs(tTotal) + " ==="
                              : "=== Pipeline complete in " + fmtMs(tTotal) + " ===");
    // The conversion checked every weight of this model: an image that is not
    // numbers is the image's, never an import to make again.
    if (!skipped.empty() && !stoppedShort) throwForSkipped(skipped, images, /*unetChecked=*/true);
    return through == images;
}

} // namespace sd
