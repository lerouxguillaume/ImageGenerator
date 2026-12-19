// A run of the pipeline on a model of the engine's format: sd::Pipeline goes
// to the engine (sd/engine/EngineRun), here a fake one that computes nothing
// (tests/engine/fake_engine.py: its pixels are all 128). What is checked is
// the app's side: what is refused before the engine is asked, the progress,
// the PNG and its generation data, a stop, a failure, the model let go.
#include "RunSupport.hpp"

#include "engine/EngineClient.hpp"
#include "engine/EngineStatus.hpp"
#include "failure/Failure.hpp"
#include "gallery/ImageMetadata.hpp"
#include "gallery/OutputGallery.hpp"
#include "platform/Subprocess.hpp"
#include "sd/ort/SdPipelineImage.hpp"
#include "sheet/ContactSheet.hpp"

#include <chrono>
#include <opencv2/core.hpp>
#include <optional>
#include <fstream>
#include <mutex>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <process.h>
#define getpid _getpid
#else
#include <unistd.h>
#endif

namespace {

using namespace std::chrono_literals;

const std::string kPython = ENGINE_TEST_PYTHON;
const fs::path    kRoot   = ENGINE_SOURCE_DIR;

// A model folder as this version's import leaves it, as far as the app reads it.
fs::path engineModel(const fs::path& dir, const char* type = "sd15") {
    fs::create_directories(dir);
    std::ofstream(dir / "model.json")
        << R"({"format": 2, "type": ")" << type << R"(", "capabilities": {"vae_encoder_available": true, )"
        << R"("lora_compatible": true, "hires_capable": true, "pixel_hires_capable": true}})";
    return dir;
}

// The pipeline's engine is the fake one, with one scenario; its starts counted.
struct Starts {
    std::mutex mutex;
    int        count = 0;
    int        get() {
        std::lock_guard lock(mutex);
        return count;
    }
};

void useFake(sd::Pipeline& pipeline, const std::string& scenario, Starts& starts) {
    engine::Times times;
    times.ready   = 10s;
    times.silence = 2s;
    times.cancel  = 2s;
    times.end     = 2s;
    pipeline.useEngine(engine::Launch{{kPython, (kRoot / "tests" / "engine" / "fake_engine.py").string(), scenario,
                                       engine::channelFlag(), std::string(Subprocess::kChannelArg)},
                                      kRoot,
                                      [&starts](const std::string& line) {
                                          std::lock_guard lock(starts.mutex);
                                          if (line.starts_with("fake engine: ")) ++starts.count;
                                      }},
                       times);
}

// What a run throws, as a failure; nothing when it does not throw.
std::optional<failure::Failure> failureOf(sd::Pipeline& pipeline, const fs::path& model, const std::string& prompt,
                                          const GenerationParams& p, const fs::path& out) {
    try {
        pipeline.run({prompt, "", out.string(), p, model.string()});
    } catch (const failure::Error& e) {
        return e.failure();
    } catch (const std::exception& e) {
        return failure::other(e.what());
    }
    return std::nullopt;
}

bool allGrey(const cv::Mat& img) {
    if (img.empty()) return false;
    double low = 0, high = 0;
    cv::minMaxLoc(img.reshape(1), &low, &high);
    return low == 128 && high == 128;
}

} // namespace

void testEngineRun(const Given& in) {
    if (kPython.empty()) {
        std::cerr << "runtime engine tests: no python3 was found at the configure; not run\n";
        return;
    }
    const fs::path model = engineModel(in.tmp / "model");

    // ── Without an engine such a model is refused, in words ─────────────────
    {
        sd::Pipeline pipeline;
        const auto refused = failureOf(pipeline, model, "a cat", smallRun(1), in.tmp / "none.png");
        CHECK(refused && refused->kind == failure::Kind::Input
              && refused->userText.find("image engine") != std::string::npos);
        CHECK(!fs::exists(in.tmp / "none.png"));
    }

    // ── A run ────────────────────────────────────────────────────────────────
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "normal", starts);
        CHECK(pipeline.noModelLoaded() && starts.get() == 0);   // nothing is started before a run needs it

        jobs::Reported<int>             step{0}, image{0};
        jobs::Reported<GenerationStage> stage{GenerationStage::Idle};
        GenerationParams p = smallRun(7);
        p.width  = 320;
        p.source = gallery::GenerationSource{};
        const fs::path out = in.tmp / "a.png";
        CHECK(pipeline.run({"a cat", "blurry", out.string(), p, model.string()},
                           {.progressStep = &step, .currentImage = &image, .stage = &stage}));
        const cv::Mat a = pixels(out);
        // The engine's pixels, at the size asked, as the PNG the app writes.
        CHECK(a.cols == 320 && a.rows == 256 && allGrey(a));
        CHECK(step.load() == 3 && image.load() == 1 && stage.load() == GenerationStage::DecodingImage);
        // With its generation data, as an image of the ONNX path has it.
        const auto record = gallery::readRecord(out);
        CHECK(record && record->seed == 7 && record->steps == 3 && record->width == 320 && record->height == 256
              && record->compiledPrompt == "a cat" && record->compiledNegative == "blurry" && record->modelType == "sd15"
              && record->sampler == "dpmpp_2m" && !record->hires.enabled);
        // The engine keeps the model: the app knows, and can have it let go.
        CHECK(!pipeline.noModelLoaded());
        pipeline.releaseModels();
        CHECK(pipeline.noModelLoaded());

        // Several images: a file each, the seed of each in its data, and the
        // sheet when asked; one the engine skipped fails the run after the others.
        GenerationParams many = smallRun(664);
        many.numImages    = 4;
        many.contactSheet = true;
        many.source       = gallery::GenerationSource{};
        const fs::path batch = in.tmp / "b.png";
        const auto     partly = failureOf(pipeline, model, "a cat", many, batch);
        CHECK(partly && partly->userText.find("Saved 3 of 4 images") != std::string::npos
              && partly->userText.find("seed 666") != std::string::npos);
        for (const int i : {1, 2, 4}) {
            const fs::path file  = gallery::batchImagePath(batch.string(), i, 4);
            const auto     data  = gallery::readRecord(file);
            CHECK(allGrey(pixels(file)) && data && data->seed == 663 + i);
        }
        CHECK(!fs::exists(gallery::batchImagePath(batch.string(), 3, 4)));
        CHECK(fs::exists(sheet::batchSheetPath(batch.string())));
        // No generation data without a source, as on the ONNX path.
        generate(pipeline, model, "a cat", smallRun(3), in.tmp / "plain.png");
        CHECK(!gallery::readRecord(in.tmp / "plain.png"));
        // The model's own size when none is asked; an SDXL model has its own.
        GenerationParams own;
        own.numSteps = 2;
        own.seed     = 1;
        CHECK(generate(pipeline, model, "a cat", own, in.tmp / "own.png").size() == cv::Size(512, 512));
        CHECK(generate(pipeline, engineModel(in.tmp / "xl", "sdxl"), "a cat", own, in.tmp / "xl.png").size()
              == cv::Size(1024, 1024));
        // Every sampler is the engine's: one that adds noise at its steps is made too.
        {
            GenerationParams noisy = smallRun(5);
            noisy.sampler = Sampler::EulerA;
            CHECK(!generate(pipeline, model, "a cat", noisy, in.tmp / "euler_a.png").empty());
        }
        // A LoRA is the engine's to fuse: the run is made, its file one that is there.
        {
            const fs::path lora = in.tmp / "a_lora.safetensors";
            std::ofstream(lora, std::ios::binary) << "the fake engine reads no file";
            GenerationParams with = smallRun(6);
            with.loras = {{lora.string(), 0.8f}};
            CHECK(!generate(pipeline, model, "a cat", with, in.tmp / "with_lora.png").empty());
        }
        // An Edit of an image as a whole: the engine is given the source at the
        // size of the run (the fake one gives its pixels back) and runs the
        // steps the strength leaves; the image says what it was made from.
        {
            const fs::path source = in.tmp / "source.png";
            CHECK(cv::imwrite(source.string(), cv::Mat(128, 160, CV_8UC3, cv::Scalar(10, 20, 30))));
            GenerationParams edit = smallRun(8);
            edit.width         = 320;
            edit.initImagePath = source.string();
            edit.strength      = 0.5f;
            edit.source        = gallery::GenerationSource{};
            jobs::Reported<int>             steps{0}, shown{0};
            jobs::Reported<GenerationStage> at{GenerationStage::Idle};
            const fs::path edited = in.tmp / "edited.png";
            CHECK(pipeline.run({"a cat", "", edited.string(), edit, model.string()},
                               {.progressStep = &steps, .currentImage = &shown, .stage = &at}));
            const cv::Mat img = pixels(edited);
            CHECK(img.cols == 320 && img.rows == 256 && steps.load() == edit.baseSteps() && edit.baseSteps() < 3);
            const cv::Vec3b corner = img.empty() ? cv::Vec3b() : img.at<cv::Vec3b>(0, 0);
            CHECK(corner == cv::Vec3b(10, 20, 30));
            const auto made = gallery::readRecord(edited);
            CHECK(made && made->img2img.enabled && !made->img2img.inpaint && made->img2img.strength == 0.5f);
            // At full strength the run starts from noise alone: no source is sent.
            edit.strength = 1.0f;
            CHECK(allGrey(generate(pipeline, model, "a cat", edit, in.tmp / "edited_whole.png")));
            // A source that cannot be read is said before the engine is asked.
            edit.initImagePath = (in.tmp / "missing.png").string();
            const auto f = failureOf(pipeline, model, "a cat", edit, in.tmp / "edited_missing.png");
            CHECK(f && f->kind == failure::Kind::Input && f->userText.find("source image") != std::string::npos);
        }
        // A second pass at a larger size: the image has the pass's size, the
        // bar counts the steps of both, and the image says what the pass was.
        for (const UpscaleMode mode : {UpscaleMode::Latent, UpscaleMode::Pixel}) {
            GenerationParams twice = smallRun(9);
            twice.hires.enabled = true;
            twice.hires.mode    = mode;
            twice.hires.scale   = 1.5f;
            twice.source        = gallery::GenerationSource{};
            jobs::Reported<int>             steps{0}, shown{0};
            jobs::Reported<GenerationStage> at{GenerationStage::Idle};
            const fs::path file = in.tmp / (mode == UpscaleMode::Latent ? "hires_latent.png" : "hires_pixel.png");
            CHECK(pipeline.run({"a cat", "", file.string(), twice, model.string()},
                               {.progressStep = &steps, .currentImage = &shown, .stage = &at}));
            const cv::Mat img = pixels(file);
            CHECK(img.cols == 384 && img.rows == 384 && allGrey(img));
            CHECK(steps.load() == twice.totalDenoiseSteps() && twice.totalDenoiseSteps() > 3);
            const auto made = gallery::readRecord(file);
            CHECK(made && made->hires.enabled && made->hires.width == 384 && made->hires.height == 384
                  && made->hires.mode == (mode == UpscaleMode::Latent ? "latent" : "pixel"));
        }
        // With an upscaler: the pass's size and steps, and the record names it.
        {
            GenerationParams twice = smallRun(9);
            twice.hires.enabled       = true;
            twice.hires.mode          = UpscaleMode::Upscaler;
            twice.hires.scale         = 1.5f;
            twice.hires.upscaler.id   = "fake_x4";
            twice.hires.upscaler.path = (in.tmp / "hires_x4.safetensors").string();
            twice.source              = gallery::GenerationSource{};
            const fs::path file = in.tmp / "hires_upscaler.png";
            // A file that is not there is said before the engine is asked.
            const auto missing = failureOf(pipeline, model, "a cat", twice, file);
            CHECK(missing && missing->kind == failure::Kind::Input
                  && missing->userText.find("Upscaler model not found") != std::string::npos);
            std::ofstream(twice.hires.upscaler.path, std::ios::binary) << "the fake engine reads no file";
            jobs::Reported<int>             steps{0};
            CHECK(pipeline.run({"a cat", "", file.string(), twice, model.string()}, {.progressStep = &steps}));
            const cv::Mat img = pixels(file);
            CHECK(img.cols == 384 && img.rows == 384 && allGrey(img) && steps.load() == twice.totalDenoiseSteps());
            const auto made = gallery::readRecord(file);
            CHECK(made && made->hires.enabled && made->hires.mode == "upscaler" && made->hires.upscaler == "fake_x4");
        }
        // The image forming: asked for by a run that has where to show it
        // (the fake engine's estimate is all 1, then all 2 in a second
        // pass), drawn by the app's own rule at the size of the pass.
        {
            const auto frameOf = [](float value, int w, int h) {
                return preview::toFrame(std::vector<float>(static_cast<std::size_t>(w) * h * 4, value), w, h,
                                        ModelType::SD15);
            };
            preview::Slot    slot;
            preview::Frame   frame;
            unsigned         seen = 0;
            GenerationParams once = smallRun(9);
            once.source           = gallery::GenerationSource{};
            const fs::path file   = in.tmp / "previewed.png";
            CHECK(pipeline.run({"a cat", "", file.string(), once, model.string()}, {.preview = &slot}));
            const cv::Mat img = pixels(file);
            CHECK(slot.take(frame, seen) && frame.w == img.cols / 8 && frame.h == img.rows / 8
                  && frame.rgba == frameOf(1.0f, frame.w, frame.h).rgba && !frame.empty());
            GenerationParams twice = once;
            twice.hires.enabled = true;
            twice.hires.mode    = UpscaleMode::Latent;
            twice.hires.scale   = 1.5f;
            CHECK(pipeline.run({"a cat", "", (in.tmp / "previewed_twice.png").string(), twice, model.string()},
                               {.preview = &slot}));
            CHECK(slot.take(frame, seen) && frame.w == 48 && frame.h == 48 && frame.rgba == frameOf(2.0f, 48, 48).rgba);
            CHECK(frameOf(2.0f, 48, 48).rgba != frameOf(1.0f, 48, 48).rgba);
        }
        // On an Edit the pass is not run, as on the ONNX path: the image keeps its size.
        {
            const fs::path source = in.tmp / "source_for_hires.png";
            CHECK(cv::imwrite(source.string(), cv::Mat(256, 256, CV_8UC3, cv::Scalar(10, 20, 30))));
            GenerationParams edit = smallRun(8);
            edit.initImagePath = source.string();
            edit.strength      = 0.5f;
            edit.hires.enabled = true;
            CHECK(generate(pipeline, model, "a cat", edit, in.tmp / "edit_hires.png").size() == cv::Size(256, 256));
        }
        // A weight on a word is the engine's to apply: the run is made.
        CHECK(!generate(pipeline, model, "a (cat:1.3)", smallRun(4), in.tmp / "weighted.png").empty());
        // One engine for all of it, and none of the run's temporary files left.
        CHECK(starts.get() == 1);
        bool left = false;
        for (const auto& entry : fs::directory_iterator(fs::temp_directory_path()))
            left = left || entry.path().filename().string().starts_with(
                               "image_generator_run_" + std::to_string(static_cast<int>(getpid())) + "_");
        CHECK(!left);
    }

    // ── The Upscale action: the engine's too, whatever the model's format ───
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "normal", starts);
        const fs::path source = in.tmp / "to_upscale.png";
        CHECK(cv::imwrite(source.string(), cv::Mat(40, 300, CV_8UC3, cv::Scalar(10, 20, 30))));
        upscale::UpscalerInfo info;
        info.id   = "fake_x4";
        info.name = "Fake";
        info.path = (in.tmp / "fake_x4.safetensors").string();
        std::ofstream(info.path, std::ios::binary) << "the fake engine reads no file";

        jobs::Reported<int> done{0}, total{0};
        const fs::path big = in.tmp / "upscaled.png";
        CHECK(sd::upscaleFile(pipeline, source.string(), big.string(), info, 4, {&done, &total}));
        // 300 x 40 in tiles of 256 that share 16: two across, one down.
        CHECK(pixels(big).size() == cv::Size(1200, 160) && allGrey(pixels(big)) && total.load() == 2 && done.load() == 2);
        CHECK(starts.get() == 1 && pipeline.noModelLoaded());
        // Fewer times than the upscaler's own: its result is reduced, as before.
        const fs::path twice = in.tmp / "upscaled_x2.png";
        CHECK(sd::upscaleFile(pipeline, source.string(), twice.string(), info, 2));
        CHECK(pixels(twice).size() == cv::Size(600, 80));
        // An upscaler that is not of the scale its description says: the
        // engine's sentence, and nothing written.
        upscale::UpscalerInfo wrong = info;
        wrong.path = (in.tmp / "fake_x2.safetensors").string();
        std::ofstream(wrong.path, std::ios::binary) << "x";
        std::string said;
        try {
            (void)sd::upscaleFile(pipeline, source.string(), (in.tmp / "wrong.png").string(), wrong, 4);
        } catch (const failure::Error& e) {
            said = e.failure().userText;
        }
        CHECK(said.find("enlarges 2 times") != std::string::npos && !fs::exists(in.tmp / "wrong.png"));
        // A file that is not there is said before the engine is asked.
        wrong.path = (in.tmp / "none.safetensors").string();
        said.clear();
        try {
            (void)sd::upscaleFile(pipeline, source.string(), (in.tmp / "wrong.png").string(), wrong, 4);
        } catch (const failure::Error& e) {
            said = e.failure().userText;
        }
        CHECK(said.find("Upscaler model not found") != std::string::npos);
        // A stop between two tiles: nothing written.
        const fs::path wide = in.tmp / "wide.png";
        CHECK(cv::imwrite(wide.string(), cv::Mat(2000, 2000, CV_8UC3, cv::Scalar(1, 2, 3))));
        std::stop_source stop;
        std::jthread     later([&stop] {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            stop.request_stop();
        });
        CHECK(!sd::upscaleFile(pipeline, wide.string(), (in.tmp / "stopped.png").string(), info, 4, {},
                               stop.get_token()));
        CHECK(!fs::exists(in.tmp / "stopped.png"));
    }
    // Without an engine the action is refused, in words.
    {
        sd::Pipeline pipeline;
        upscale::UpscalerInfo info;
        info.path = (in.tmp / "fake_x4.safetensors").string();
        std::string said;
        try {
            (void)sd::upscaleFile(pipeline, (in.tmp / "to_upscale.png").string(), (in.tmp / "no.png").string(), info, 4);
        } catch (const failure::Error& e) {
            said = e.failure().userText;
        }
        CHECK(said.find("image engine") != std::string::npos);
    }

    // ── Refused before the engine is asked: nothing is started ──────────────
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "normal", starts);
        const auto refused = [&](const GenerationParams& p, const std::string& named, const std::string& prompt = "a cat") {
            const auto f = failureOf(pipeline, model, prompt, p, in.tmp / "refused.png");
            const bool ok = f && f->kind == failure::Kind::Input && f->userText.find(named) != std::string::npos
                            && f->userText.find("not built yet") != std::string::npos;
            if (!ok) std::cerr << "  for " << named << ": " << (f ? f->userText : "no failure") << "\n";
            return ok;
        };
        // A LoRA whose file is not there: said before the engine is asked.
        {
            GenerationParams p = smallRun(1);
            p.loras.push_back({(in.tmp / "missing.safetensors").string(), 1.0f});
            const auto f = failureOf(pipeline, model, "a cat", p, in.tmp / "refused.png");
            CHECK(f && f->kind == failure::Kind::Input
                  && f->userText.find("Could not read the LoRA file") != std::string::npos);
        }
        { GenerationParams p = smallRun(1); p.initImagePath = "a.png"; p.maskPath = "m.png"; CHECK(refused(p, "Redrawing")); }
        { GenerationParams p = smallRun(1); p.control.modelDir = "/c"; CHECK(refused(p, "ControlNet")); }
        // A run on an image in memory (the faces fixed, an image sharpened).
        {
            GenerationParams p = smallRun(1);
            p.initImagePath = "a.png";
            std::string said;
            try {
                sd::runPipelineOnImage(pipeline, {"a cat", "", "", p, model.string()},
                                       cv::Mat(256, 256, CV_8UC3, cv::Scalar(9, 9, 9)), cv::Mat());
            } catch (const std::exception& e) {
                said = e.what();
            }
            CHECK(said.find("not built yet") != std::string::npos);
        }
        CHECK(!fs::exists(in.tmp / "refused.png") && starts.get() == 0 && pipeline.noModelLoaded());
    }

    // ── The Python that is not there ─────────────────────────────────────────
    {
        sd::Pipeline pipeline;
        pipeline.useEngine(engine::Launch{{(in.tmp / "python_env" / "bin" / "python").string(), "-m", "engine"},
                                          in.tmp, [](const std::string&) {}});
        const auto refused = failureOf(pipeline, model, "a cat", smallRun(1), in.tmp / "nopython.png");
        CHECK(refused && refused->kind == failure::Kind::Input
              && refused->userText.find("Python packages, which are not installed") != std::string::npos);
    }

    // ── The engine started early, and stopped around a change of packages ───
    {
        sd::Pipeline pipeline;
        // Without an engine, and with one whose Python is not there: nothing.
        pipeline.startEngine();
        pipeline.useEngine(engine::Launch{{(in.tmp / "python_env" / "bin" / "python").string(), "-m", "engine"},
                                          in.tmp, [](const std::string&) {}});
        std::mutex                 mutex;
        std::vector<engine::State> told;
        pipeline.onEngineState([&](engine::State state, const std::string&) {
            std::lock_guard lock(mutex);
            told.push_back(state);
        });
        pipeline.startEngine();
        std::lock_guard lock(mutex);
        CHECK(told.empty());
    }
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "normal", starts);
        std::mutex                 mutex;
        std::vector<engine::State> told;
        pipeline.onEngineState([&](engine::State state, const std::string&) {
            std::lock_guard lock(mutex);
            told.push_back(state);
        });
        const auto toldNow = [&] {
            std::lock_guard lock(mutex);
            return told;
        };
        using S = engine::State;
        pipeline.startEngine();
        CHECK(starts.get() == 1 && toldNow() == std::vector<S>({S::Starting, S::Ready}));
        // The run is made by the engine that was started.
        CHECK(allGrey(generate(pipeline, model, "a cat", smallRun(1), in.tmp / "early.png")));
        CHECK(starts.get() == 1 && !pipeline.noModelLoaded());

        // The packages change: no engine meanwhile, a run refused with the
        // reason and nothing started for it, a start asked for nothing.
        bool             changed = false;
        std::optional<failure::Failure> refused;
        pipeline.withEngineStopped([&] {
            changed = toldNow().back() == S::Stopped && pipeline.noModelLoaded();
            pipeline.startEngine();
            refused = failureOf(pipeline, model, "a cat", smallRun(1), in.tmp / "paused.png");
        });
        CHECK(changed && starts.get() == 2);   // one more, started after the change
        CHECK(refused && refused->kind == failure::Kind::Input && refused->userText == engine::kWhyPaused);
        CHECK(!fs::exists(in.tmp / "paused.png"));
        CHECK(toldNow().back() == S::Ready);
        CHECK(allGrey(generate(pipeline, model, "a cat", smallRun(1), in.tmp / "after_change.png")));
        CHECK(starts.get() == 2);

        // An action that throws gives the engine back all the same.
        try {
            pipeline.withEngineStopped([] { throw std::runtime_error("pip"); });
        } catch (const std::exception&) {}
        CHECK(starts.get() == 3 && toldNow().back() == S::Ready);
        pipeline.onEngineState({});
    }
    {
        // An engine that is not started again is, after the packages changed.
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "fatal", starts);
        std::mutex               mutex;
        std::vector<std::string> whys;
        pipeline.onEngineState([&](engine::State state, const std::string& why) {
            std::lock_guard lock(mutex);
            if (state == engine::State::Unusable) whys.push_back(why);
        });
        pipeline.startEngine();
        pipeline.startEngine();   // not tried again by itself
        CHECK(starts.get() == 1);
        pipeline.withEngineStopped([] {});
        CHECK(starts.get() == 2);
        pipeline.resetEngine();
        pipeline.startEngine();
        CHECK(starts.get() == 3);
        pipeline.onEngineState({});
        std::lock_guard lock(mutex);
        CHECK(whys.size() == 3 && !whys.front().empty());
    }

    // ── A stop ───────────────────────────────────────────────────────────────
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "normal", starts);
        jobs::Reported<int> step{0};
        std::stop_source    stop;
        GenerationParams    p = smallRun(1);
        p.numSteps  = 1000;
        p.numImages = 2;
        const fs::path out = in.tmp / "stopped.png";
        bool made = true;
        {
            const auto watcher = stopWhen(stop, [&step] { return step.load() >= 2; });
            made = pipeline.run({"a cat", "", out.string(), p, model.string()},
                                {.progressStep = &step, .stopToken = stop.get_token()});
        }
        CHECK(!made && step.load() < 500);
        CHECK(!fs::exists(gallery::batchImagePath(out.string(), 1, 2)));
        // Asked before the run: the engine is not asked.
        CHECK(!pipeline.run({"a cat", "", out.string(), smallRun(1), model.string()}, {.stopToken = stop.get_token()}));
        // The engine is well: the next run is made, by the same one.
        CHECK(allGrey(generate(pipeline, model, "a cat", smallRun(2), in.tmp / "after.png")));
        CHECK(starts.get() == 1);
    }

    // ── The engine's failures, as the commands report them ──────────────────
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "fail:out_of_memory", starts);
        const auto full = failureOf(pipeline, model, "a cat", smallRun(1), in.tmp / "full.png");
        CHECK(full && full->kind == failure::Kind::CardFull);
        // The engine let its model go by itself; the app's own exit after a
        // GPU error of ONNX Runtime is not for this.
        CHECK(pipeline.noModelLoaded() && !pipeline.inferenceFailureSeen());
    }
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "crash_on_job", starts);
        const auto crashed = failureOf(pipeline, model, "a cat", smallRun(1), in.tmp / "crashed.png");
        CHECK(crashed && crashed->userText.find("stopped unexpectedly") != std::string::npos);
        CHECK(pipeline.noModelLoaded());   // an engine that ended holds nothing
        CHECK(!fs::exists(in.tmp / "crashed.png"));
    }
    {
        // Pixels that are not the image's size: a failure, never a wrong image saved.
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "short_image", starts);
        const auto unread = failureOf(pipeline, model, "a cat", smallRun(1), in.tmp / "short.png");
        CHECK(unread && unread->userText.find("could not be read") != std::string::npos);
        CHECK(!fs::exists(in.tmp / "short.png"));
    }

    // ── The engine's model and the cache's: one at a time ───────────────────
    {
        sd::Pipeline pipeline;
        Starts       starts;
        useFake(pipeline, "normal", starts);
        generate(pipeline, model, "a cat", smallRun(1), in.tmp / "e.png");
        const cv::Mat toy = generate(pipeline, in, "a cat", smallRun(1), in.tmp / "t.png");
        CHECK(toy.cols == 256 && !allGrey(toy) && !pipeline.noModelLoaded());
        CHECK(allGrey(generate(pipeline, model, "a cat", smallRun(1), in.tmp / "e2.png")));
        bool ran = false;
        pipeline.withModelsReleased([&] { ran = pipeline.noModelLoaded() || true; });
        CHECK(ran && pipeline.noModelLoaded());
    }
}
