// A generation end to end (sd::Pipeline), on the toy model.
#include "RuntimeTests.hpp"

#include "gallery/ImageMetadata.hpp"
#include "gallery/OutputGallery.hpp"
#include "sd/core/GenerationParams.hpp"
#include "sd/ort/SdPipeline.hpp"

#include <atomic>
#include <chrono>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <stop_token>
#include <string>
#include <thread>

namespace {

// The smallest run there is: 256 x 256 (a 32 x 32 latent), three steps.
GenerationParams smallRun(std::int64_t seed) {
    GenerationParams p;
    p.width    = 256;
    p.height   = 256;
    p.numSteps = 3;
    p.seed     = seed;
    return p;
}

cv::Mat pixels(const fs::path& file) { return cv::imread(file.string(), cv::IMREAD_COLOR); }

bool samePixels(const cv::Mat& a, const cv::Mat& b) {
    return !a.empty() && a.size() == b.size() && a.type() == b.type() && cv::norm(a, b, cv::NORM_INF) == 0.0;
}

// One run of `prompt` to `out`; its pixels.
cv::Mat generate(sd::Pipeline& pipeline, const Given& in, const std::string& prompt, const GenerationParams& p,
                 const fs::path& out) {
    pipeline.run(prompt, "", out.string(), p, in.toy.string(), nullptr, nullptr);
    return pixels(out);
}

} // namespace

void testRun(const Given& in) {
    sd::Pipeline pipeline;
    CHECK(pipeline.noModelLoaded() && !pipeline.inferenceFailureSeen());

    // A run writes its image, at the size asked, and counts its steps.
    std::atomic<int>             step{0}, image{0};
    std::atomic<GenerationStage> stage{GenerationStage::Idle};
    const fs::path out = in.tmp / "a.png";
    pipeline.run("a cat", "blurry", out.string(), smallRun(7), in.toy.string(), &step, &image, {}, &stage);
    const cv::Mat a = pixels(out);
    CHECK(a.cols == 256 && a.rows == 256);
    CHECK(step.load() == 3 && image.load() == 1);
    CHECK(stage.load() == GenerationStage::DecodingImage);
    // The model stays loaded for the next run.
    CHECK(!pipeline.noModelLoaded());
    // No generation data without a source (GenerationParams::source).
    CHECK(!gallery::readRecord(out));

    // The seed decides the image: the same one gives the same pixels, the
    // next one others. So do the prompt and the negative prompt: the text
    // reaches the UNet.
    CHECK(samePixels(generate(pipeline, in, "a cat", smallRun(7), in.tmp / "a2.png"),
                     generate(pipeline, in, "a cat", smallRun(7), in.tmp / "a3.png")));
    const cv::Mat cat7 = pixels(in.tmp / "a2.png");
    const cv::Mat cat8 = generate(pipeline, in, "a cat", smallRun(8), in.tmp / "b.png");
    CHECK(!samePixels(cat7, cat8));
    CHECK(!samePixels(cat7, generate(pipeline, in, "a dog", smallRun(7), in.tmp / "c.png")));
    CHECK(!samePixels(cat7, a));   // `a` had a negative prompt
    // A prompt of several chunks runs (the UNet's text length was freed at load).
    {
        std::string longPrompt;
        for (int i = 0; i < 120; ++i) longPrompt += "a very long prompt about a cat, ";
        const cv::Mat big = generate(pipeline, in, longPrompt, smallRun(7), in.tmp / "long.png");
        CHECK(big.cols == 256 && !samePixels(big, cat7));
    }

    // A batch: one file per image, numbered, the seeds N and N + 1.
    {
        GenerationParams batch = smallRun(7);
        batch.numImages = 2;
        const fs::path base = in.tmp / "batch.png";
        std::atomic<int> current{0};
        pipeline.run("a cat", "", base.string(), batch, in.toy.string(), nullptr, &current);
        CHECK(current.load() == 2);
        CHECK(!fs::exists(base));
        CHECK(samePixels(pixels(gallery::batchImagePath(base.string(), 1, 2)), cat7));
        CHECK(samePixels(pixels(gallery::batchImagePath(base.string(), 2, 2)), cat8));
    }

    // With a source, the file carries its generation data, as run.
    {
        GenerationParams withData = smallRun(7);
        withData.source = gallery::GenerationSource{{}, "toy", "Toy model"};
        const fs::path file = in.tmp / "data.png";
        CHECK(samePixels(generate(pipeline, in, "a cat", withData, file), cat7));
        const auto record = gallery::readRecord(file);
        CHECK(record.has_value());
        if (record) {
            CHECK(record->seed == 7 && record->steps == 3);
            CHECK(record->modelId == "toy" && record->modelName == "Toy model" && record->modelType == "sd15");
            CHECK(record->compiledPrompt == "a cat");
        }
    }

    // Another size, of the family's range.
    {
        GenerationParams wide = smallRun(7);
        wide.width = 384;
        const cv::Mat w = generate(pipeline, in, "a cat", wide, in.tmp / "wide.png");
        CHECK(w.cols == 384 && w.rows == 256);
    }

    // Released: nothing is loaded, and the next run loads the model and gives
    // the same image.
    pipeline.releaseModels();
    CHECK(pipeline.noModelLoaded());
    CHECK(samePixels(generate(pipeline, in, "a cat", smallRun(7), in.tmp / "again.png"), cat7));
    CHECK(!pipeline.inferenceFailureSeen());
}

void testRunStopped(const Given& in) {
    sd::Pipeline pipeline;
    const cv::Mat reference = generate(pipeline, in, "a cat", smallRun(7), in.tmp / "reference.png");

    // Stopped before it starts: the run returns, nothing is written.
    {
        std::stop_source stop;
        stop.request_stop();
        const fs::path out = in.tmp / "before.png";
        pipeline.run("a cat", "", out.string(), smallRun(7), in.toy.string(), nullptr, nullptr, stop.get_token());
        CHECK(!fs::exists(out));
    }

    // Stopped during the denoising: the run returns before its last step,
    // nothing is written.
    {
        GenerationParams longRun = smallRun(7);
        longRun.numSteps = 150;   // the most a run takes: a toy step is under a millisecond
        std::atomic<int> step{0};
        std::stop_source stop;
        std::jthread watcher([&](const std::stop_token& done) {
            while (!done.stop_requested() && step.load() < 5) std::this_thread::sleep_for(std::chrono::microseconds(50));
            stop.request_stop();
        });
        const fs::path out = in.tmp / "during.png";
        pipeline.run("a cat", "", out.string(), longRun, in.toy.string(), &step, nullptr, stop.get_token());
        watcher.request_stop();
        watcher.join();
        CHECK(step.load() >= 5 && step.load() < 150);
        CHECK(!fs::exists(out));
    }

    // The next run is not stopped by the one before, and gives the same image
    // as before the stops: nothing of a stopped run stays in the loaded model.
    CHECK(!pipeline.noModelLoaded());
    CHECK(samePixels(generate(pipeline, in, "a cat", smallRun(7), in.tmp / "after.png"), reference));
    CHECK(!pipeline.inferenceFailureSeen());
}

void testRunRefused(const Given& in) {
    sd::Pipeline pipeline;
    const auto refusal = [&](const GenerationParams& p, const std::string& modelDir) {
        try {
            pipeline.run("a cat", "", (in.tmp / "refused.png").string(), p, modelDir, nullptr, nullptr);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };

    // A folder that is not there is named as such, before anything is loaded.
    CHECK(refusal(smallRun(7), (in.tmp / "nowhere").string()).find("Model folder not found") != std::string::npos);
    CHECK(pipeline.noModelLoaded());

    // An Edit on a model with no VAE encoder: an error, never an image made
    // from the prompt alone. Said before the load.
    {
        const fs::path source = in.tmp / "source.png";
        cv::imwrite(source.string(), cv::Mat(256, 256, CV_8UC3, cv::Scalar(40, 90, 160)));
        GenerationParams edit = smallRun(7);
        edit.initImagePath = source.string();
        edit.strength      = 0.5f;
        CHECK(refusal(edit, in.toy.string()).find("no VAE encoder") != std::string::npos);
        CHECK(pipeline.noModelLoaded());
        // A source that cannot be read: named, before the load too.
        edit.initImagePath = (in.tmp / "missing.png").string();
        CHECK(refusal(edit, in.toy.string()).find("missing.png") != std::string::npos);
    }
    CHECK(!fs::exists(in.tmp / "refused.png"));
    CHECK(!pipeline.inferenceFailureSeen());
}

void testPipelines(const Given& in) {
    // Two pipelines share nothing: each has its model, and releasing one
    // leaves the other's.
    sd::Pipeline one, two;
    const cv::Mat a = generate(one, in, "a cat", smallRun(7), in.tmp / "one.png");
    const cv::Mat b = generate(two, in, "a cat", smallRun(7), in.tmp / "two.png");
    CHECK(samePixels(a, b));
    CHECK(!one.noModelLoaded() && !two.noModelLoaded());
    one.releaseModels();
    CHECK(one.noModelLoaded() && !two.noModelLoaded());

    // withModelsReleased: the action runs with nothing loaded and no run under
    // way (a model's files can be replaced), and a run started meanwhile waits
    // for it.
    {
        bool             ran = false;
        std::atomic<bool> runDone{false};
        std::jthread     runner;
        two.withModelsReleased([&] {
            ran = true;
            // "No model loaded" is not answered while the pipeline is held.
            CHECK(!two.noModelLoaded());
            runner = std::jthread([&] {
                generate(two, in, "a cat", smallRun(8), in.tmp / "waited.png");
                runDone.store(true);
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            CHECK(!runDone.load() && !fs::exists(in.tmp / "waited.png"));
        });
        CHECK(ran);
        runner.join();
        CHECK(runDone.load() && fs::exists(in.tmp / "waited.png"));
        CHECK(!two.noModelLoaded());
    }
    // The model was freed for the action: replaced files are read by the next run.
    {
        bool emptyInside = false;
        two.withModelsReleased([&] { emptyInside = true; });
        CHECK(emptyInside && two.noModelLoaded());
    }
}
