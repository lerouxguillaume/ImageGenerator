// The runs that start from an image or go on from one: an Edit (img2img),
// inpainting, the hires pass, on the toy model and its VAE encoder.
#include "RunSupport.hpp"

#include "sd/ort/Sharpen.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <opencv2/imgproc.hpp>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace {

// A source image with something in it: a gradient and a disc.
fs::path writeSource(const fs::path& file) {
    cv::Mat img(256, 256, CV_8UC3);
    for (int y = 0; y < img.rows; ++y)
        for (int x = 0; x < img.cols; ++x)
            img.at<cv::Vec3b>(y, x) = {static_cast<uchar>(x), static_cast<uchar>(y), static_cast<uchar>(255 - x)};
    cv::circle(img, {128, 128}, 60, {30, 200, 240}, cv::FILLED);
    cv::imwrite(file.string(), img);
    return file;
}

} // namespace

void testEdit(const Given& in) {
    sd::Pipeline   pipeline;
    const fs::path source = writeSource(in.tmp / "source.png");
    const cv::Mat  fromText = generate(pipeline, in, "a cat", smallRun(7), in.tmp / "text.png");

    GenerationParams edit = smallRun(7);
    edit.numSteps      = 8;
    edit.initImagePath = source.string();
    edit.strength      = 0.5f;

    // An Edit runs the part of the steps its strength leaves, and its image
    // comes from the source: another source gives another image.
    jobs::Reported<int> step{0};
    pipeline.run({"a cat", "", (in.tmp / "edit.png").string(), edit, in.toy.string()}, {.progressStep = &step});
    const cv::Mat edited = pixels(in.tmp / "edit.png");
    CHECK(edited.cols == 256 && edited.rows == 256);
    CHECK(step.load() == edit.baseSteps() && edit.baseSteps() == 4);
    CHECK(!samePixels(edited, fromText));
    CHECK(samePixels(edited, generate(pipeline, in, "a cat", edit, in.tmp / "edit2.png")));
    {
        cv::Mat other = pixels(source);
        cv::flip(other, other, 1);
        cv::imwrite((in.tmp / "flipped.png").string(), other);
        GenerationParams fromOther = edit;
        fromOther.initImagePath = (in.tmp / "flipped.png").string();
        CHECK(!samePixels(edited, generate(pipeline, in, "a cat", fromOther, in.tmp / "edit3.png")));
    }
    // The strength and the seed both count.
    {
        GenerationParams stronger = edit;
        stronger.strength = 0.9f;
        CHECK(!samePixels(edited, generate(pipeline, in, "a cat", stronger, in.tmp / "edit4.png")));
        GenerationParams otherSeed = edit;
        otherSeed.seed = 8;
        CHECK(!samePixels(edited, generate(pipeline, in, "a cat", otherSeed, in.tmp / "edit5.png")));
    }
    // The size of an Edit without a size asked is its source's.
    {
        GenerationParams noSize = edit;
        noSize.width = noSize.height = 0;
        const cv::Mat same = generate(pipeline, in, "a cat", noSize, in.tmp / "edit6.png");
        CHECK(same.cols == 256 && same.rows == 256);
    }
    // The source is not touched.
    CHECK(samePixels(pixels(source), pixels(writeSource(in.tmp / "source_again.png"))));
}

void testInpainting(const Given& in) {
    sd::Pipeline   pipeline;
    const fs::path source = writeSource(in.tmp / "source.png");
    const cv::Mat  before = pixels(source);

    // A mask painted in memory, as the window's brush gives it: a square in
    // the middle is redrawn.
    GenerationParams paint = smallRun(7);
    paint.numSteps      = 6;
    paint.initImagePath = source.string();
    paint.strength      = 1.0f;
    paint.maskW = paint.maskH = 256;
    paint.maskGrey.assign(std::size_t{256} * 256, 0);
    for (int y = 96; y < 160; ++y)
        for (int x = 96; x < 160; ++x) paint.maskGrey[static_cast<std::size_t>(y) * 256 + x] = 255;

    const cv::Mat painted = generate(pipeline, in, "a cat", paint, in.tmp / "painted.png");
    CHECK(painted.cols == 256 && painted.rows == 256);
    // Outside the painted area, away from its soft edge, the pixels are the
    // source's own; inside they are not.
    const cv::Rect corner(0, 0, 48, 48), far(200, 200, 56, 56), middle(112, 112, 32, 32);
    if (painted.cols == 256 && painted.rows == 256) {
        CHECK(samePixels(painted(corner), before(corner)));
        CHECK(samePixels(painted(far), before(far)));
        CHECK(!samePixels(painted(middle), before(middle)));
    }
    // The same mask from a file gives the same image.
    {
        const fs::path maskFile = in.tmp / "mask.png";
        cv::imwrite(maskFile.string(), cv::Mat(256, 256, CV_8UC1, paint.maskGrey.data()).clone());
        GenerationParams fromFile = paint;
        fromFile.maskGrey.clear();
        fromFile.maskW = fromFile.maskH = 0;
        fromFile.maskPath = maskFile.string();
        CHECK(samePixels(painted, generate(pipeline, in, "a cat", fromFile, in.tmp / "painted2.png")));
    }
    // Another seed redraws the area otherwise and leaves the rest as it is.
    {
        GenerationParams otherSeed = paint;
        otherSeed.seed = 8;
        const cv::Mat other = generate(pipeline, in, "a cat", otherSeed, in.tmp / "painted3.png");
        if (other.cols == 256 && other.rows == 256) {
            CHECK(!samePixels(other(middle), painted(middle)));
            CHECK(samePixels(other(corner), before(corner)));
        }
    }
}

void testHires(const Given& in) {
    sd::Pipeline pipeline;
    const cv::Mat base = generate(pipeline, in, "a cat", smallRun(7), in.tmp / "base.png");

    GenerationParams hires = smallRun(7);
    hires.hires.enabled  = true;
    hires.hires.scale    = 1.5f;
    hires.hires.strength = 0.5f;
    hires.hires.steps    = 6;

    // Each mode gives an image of the larger size, after the steps of both passes.
    const auto run = [&](UpscaleMode mode, const char* name, std::int64_t seed = 7) {
        GenerationParams p = hires;
        p.hires.mode = mode;
        p.seed       = seed;
        jobs::Reported<int>             step{0};
        jobs::Reported<GenerationStage> stage{GenerationStage::Idle};
        pipeline.run({"a cat", "", (in.tmp / name).string(), p, in.toy.string()},
                     {.progressStep = &step, .stage = &stage});
        CHECK(step.load() == p.totalDenoiseSteps());
        return pixels(in.tmp / name);
    };
    CHECK(hires.totalDenoiseSteps() == 3 + 3);
    const cv::Mat latent = run(UpscaleMode::Latent, "latent.png");
    const cv::Mat pixel  = run(UpscaleMode::Pixel, "pixel.png");
    CHECK(latent.cols == 384 && latent.rows == 384);
    CHECK(pixel.cols == 384 && pixel.rows == 384);
    CHECK(!samePixels(latent, pixel));
    // Sharpen detail: the pass given to the plain image's file makes the image
    // of the run that has it (kept as a PNG, nothing of the decode is lost).
    {
        GenerationParams p = hires;
        p.hires.mode = UpscaleMode::Pixel;
        const sd::SharpenRequest asked{(in.tmp / "base.png").string(), (in.tmp / "sharp.png").string(),
                                       in.toy.string(), "a cat", "", p};
        jobs::Reported<int> step{0}, steps{0};
        sd::RunHooks        hooks;
        hooks.progressStep = &step;
        CHECK(sd::sharpenFile(pipeline, asked, hooks, &steps));
        CHECK(samePixels(pixel, pixels(in.tmp / "sharp.png")));
        CHECK(steps.load() == 3 && step.load() == 3);
        // From a pipeline that has no model yet, the same.
        sd::Pipeline fresh;
        CHECK(sd::sharpenFile(fresh, asked));
        CHECK(samePixels(pixel, pixels(in.tmp / "sharp.png")));
        // A stop before it writes nothing.
        fs::remove(in.tmp / "sharp.png");
        std::stop_source stop;
        stop.request_stop();
        hooks.stopToken = stop.get_token();
        CHECK(!sd::sharpenFile(pipeline, asked, hooks) && !fs::exists(in.tmp / "sharp.png"));
    }
    // The same run again gives the same image: the hires pass has its own
    // noise, from the image's seed.
    CHECK(samePixels(latent, run(UpscaleMode::Latent, "latent2.png")));
    CHECK(samePixels(pixel, run(UpscaleMode::Pixel, "pixel2.png")));
    CHECK(!samePixels(pixel, run(UpscaleMode::Pixel, "pixel3.png", 8)));

    // A run without hires after one with it is the plain image again: nothing
    // of the larger size stays in the loaded model.
    CHECK(samePixels(base, generate(pipeline, in, "a cat", smallRun(7), in.tmp / "base2.png")));

    // A stop during the hires pass writes nothing, and the next plain run is
    // the plain image (the golden harness's cancel-restore, on the toy).
    {
        GenerationParams longHires = hires;
        longHires.hires.mode  = UpscaleMode::Pixel;
        longHires.hires.steps = 150;
        jobs::Reported<int>             step{0};
        jobs::Reported<GenerationStage> stage{GenerationStage::Idle};
        const fs::path out = in.tmp / "stopped.png";
        bool landed = false;   // the stop came before the last step (stopWhen)
        for (int attempt = 0; attempt < kStopAttempts && !landed; ++attempt) {
            fs::remove(out);
            step.store(0);
            stage.store(GenerationStage::Idle);
            std::stop_source stop;
            {
                const std::jthread watcher = stopWhen(stop, [&step, &stage] {
                    return stage.load() == GenerationStage::HiresDenoising && step.load() >= 6;
                });
                pipeline.run({"a cat", "", out.string(), longHires, in.toy.string()},
                             {.progressStep = &step, .stage = &stage, .stopToken = stop.get_token()});
            }
            landed = step.load() < longHires.totalDenoiseSteps();
        }
        CHECK(landed);
        CHECK(!fs::exists(out));
        CHECK(samePixels(base, generate(pipeline, in, "a cat", smallRun(7), in.tmp / "base3.png")));
    }

    // Hires is not applied to an Edit: the image keeps the size of its source.
    {
        GenerationParams edit = hires;
        edit.initImagePath = writeSource(in.tmp / "source.png").string();
        edit.strength      = 0.5f;
        const cv::Mat e = generate(pipeline, in, "a cat", edit, in.tmp / "edit.png");
        CHECK(e.cols == 256 && e.rows == 256);
    }
}
