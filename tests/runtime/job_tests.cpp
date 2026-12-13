// A job end to end, as the window runs one (window::JobQueue): the screen's
// request built by jobbuilder, the job posted to the worker (jobs::Runner),
// GenerationService's run on the real pipeline, and what the window reads
// back: the outcome collected, the status, the file. On the toy model.
#include "RunSupport.hpp"

#include "config/AppConfig.hpp"
#include "gallery/ImageMetadata.hpp"
#include "gallery/OutputGallery.hpp"
#include "job/GenerationService.hpp"
#include "job/JobRunner.hpp"
#include "job/ScreenRequest.hpp"
#include "models/ModelSelection.hpp"
#include "prompt/PromptParser.hpp"
#include "recolour/RecolourFile.hpp"
#include "sd/ort/SdPipeline.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

// The toy model as the model list gives it. Its UNet and VAE take any size
// (testHires), so the size asked for is kept, as on an imported model that
// says so.
std::optional<models::Entry> toyEntry(const fs::path& modelDir) {
    ImportedModel model;
    model.id                        = "toy";
    model.name                      = "Toy model";
    model.arch                      = "sd15";
    model.onnxPath                  = modelDir;
    model.capabilities.hiresCapable = true;
    return models::entryOf(model);
}

// The job the window's Generate makes (JobQueue::generate): the screen as it
// holds it, the seed locked at `seed`, through requestOf and build().
jobbuilder::Built windowJob(const fs::path& modelDir, const fs::path& out, std::int64_t seed,
                            int steps = 3, int images = 1) {
    jobbuilder::Screen screen;
    if (const auto entry = toyEntry(modelDir)) screen.model = *entry;
    screen.outputPath       = out.string();
    screen.typedPrompt      = PromptParser::parse("a cat", "blurry");
    screen.panel            = smallRun(seed);
    screen.panel.numSteps   = steps;
    screen.panel.numImages  = images;
    screen.seedLocked       = true;
    screen.seedText         = std::to_string(seed);
    screen.freshSeed        = seed + 1000;   // never used: the field gives the seed
    const AppConfig settings;
    return jobbuilder::build(jobbuilder::requestOf(screen, settings, {}));
}

// Posts `job` to the worker as JobQueue does.
bool postGeneration(jobs::Runner& runner, const GenerationService& service, GenerationJob job) {
    const int images = job.params.numImages;
    return runner.post({GenerationStage::Idle, 1, images,
                        [job = std::move(job), &service](std::stop_token stop, GenerationProgress progress) {
                            return service.run(job, progress, std::move(stop));
                        }});
}

// The job's end as the window collects it; nothing when it does not end
// within a minute (a toy job takes milliseconds).
std::optional<JobOutcome> outcomeOf(jobs::Runner& runner) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (std::chrono::steady_clock::now() < deadline) {
        if (std::optional<JobOutcome> outcome = runner.collect()) return outcome;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return std::nullopt;
}

// The job's preview has no frame left (what the window would show next).
bool previewEmpty(JobStatus& status) {
    preview::Frame frame;
    unsigned       seen = ~0u;
    status.preview.take(frame, seen);
    return frame.empty();
}

bool endedAs(const std::optional<JobOutcome>& outcome, JobOutcome::Kind kind) {
    return outcome && outcome->kind == kind;
}

} // namespace

void testJobDone(const Given& in) {
    sd::Pipeline            pipeline;
    const GenerationService service(pipeline);
    jobs::Runner            runner;
    JobStatus&              status = runner.status();

    // What the window is told, on the worker's thread: a change at each step,
    // a frame of the preview before each step is counted, and the end once
    // the outcome is there to collect.
    std::atomic<int>  told{0};
    std::atomic<bool> frameSeen{false}, endTold{false};
    unsigned          seen = 0;   // the worker's only
    status.onChange([&] {
        ++told;
        preview::Frame frame;
        if (status.preview.take(frame, seen) && !frame.empty()) frameSeen = true;
        if (status.finished()) endTold = true;
    });

    // The job as built: the size asked, the seed of the field, the steps.
    const fs::path          out   = in.tmp / "done.png";
    const jobbuilder::Built built = windowJob(in.toy, out, 7);
    CHECK(built.job.params.width == 256 && built.job.params.height == 256);
    CHECK(built.job.params.numSteps == 3 && built.seed.value == 7 && !built.seed.drawn);
    CHECK(built.job.modelDir == in.toy.string());

    // One job at a time: a second post before the first is collected is refused.
    CHECK(postGeneration(runner, service, built.job));
    CHECK(runner.busy());
    CHECK(!postGeneration(runner, service, built.job));

    // Done, nothing for the banner; the status at its end; the preview
    // emptied, so that the last frame is not the next job's.
    const std::optional<JobOutcome> outcome = outcomeOf(runner);
    CHECK(endedAs(outcome, JobOutcome::Kind::Done));
    CHECK(outcome && !outcome->shown());
    CHECK(status.stage.load() == GenerationStage::Done);
    CHECK(status.step.load() == 3 && status.image.load() == 1 && status.imageTotal.load() == 1);
    CHECK(previewEmpty(status));
    CHECK(told.load() > 0 && frameSeen.load() && endTold.load());
    // Collected once; the worker is free for the next job.
    CHECK(!runner.busy() && !runner.collect());

    // The file, at the size built, with the screen's data: the prompt as
    // typed, the strings the text encoder got, the seed, the model.
    const cv::Mat image = pixels(out);
    CHECK(image.cols == 256 && image.rows == 256);
    const auto record = gallery::readRecord(out);
    CHECK(record.has_value());
    if (record) {
        CHECK(record->prompt == PromptParser::parse("a cat", "blurry"));
        CHECK(record->compiledPrompt == "a cat" && record->compiledNegative == "blurry");
        CHECK(record->seed == 7 && record->steps == 3);
        CHECK(record->modelId == "toy" && record->modelName == "Toy model");
    }

    // The service adds nothing to the run and loses nothing of it: the same
    // job on the pipeline itself gives the same pixels.
    {
        const fs::path direct = in.tmp / "direct.png";
        pipeline.run({built.job.prompt, built.job.negativePrompt, direct.string(), built.job.params,
                      built.job.modelDir});
        CHECK(samePixels(pixels(direct), image));
    }

    // A batch: one file per image, numbered; the status counts the images.
    {
        const fs::path          base  = in.tmp / "batch.png";
        const jobbuilder::Built batch = windowJob(in.toy, base, 7, 3, 2);
        CHECK(postGeneration(runner, service, batch.job));
        CHECK(endedAs(outcomeOf(runner), JobOutcome::Kind::Done));
        CHECK(status.image.load() == 2 && status.imageTotal.load() == 2);
        CHECK(!fs::exists(base));
        CHECK(samePixels(pixels(gallery::batchImagePath(base.string(), 1, 2)), image));
        CHECK(fs::exists(gallery::batchImagePath(base.string(), 2, 2)));
    }
    CHECK(!pipeline.inferenceFailureSeen());
}

void testJobStopped(const Given& in) {
    sd::Pipeline            pipeline;
    const GenerationService service(pipeline);
    jobs::Runner            runner;
    JobStatus&              status = runner.status();

    const fs::path reference = in.tmp / "reference.png";
    CHECK(postGeneration(runner, service, windowJob(in.toy, reference, 7).job));
    CHECK(endedAs(outcomeOf(runner), JobOutcome::Kind::Done));

    // Cancel during the denoising (the window's runner.stop()): Stopped, no
    // banner, no file, the stage not Done, the preview emptied. A stop that
    // comes after the last step stops nothing, and the attempt is made again
    // (kStopAttempts, RunSupport.hpp).
    const fs::path            out = in.tmp / "stopped.png";
    std::optional<JobOutcome> outcome;
    bool                      landed = false;
    for (int attempt = 0; attempt < kStopAttempts && !landed; ++attempt) {
        fs::remove(out);
        CHECK(postGeneration(runner, service, windowJob(in.toy, out, 7, 150).job));
        while (status.step.load() < 5 && !status.finished()) std::this_thread::yield();
        runner.stop();
        CHECK(runner.stopAsked());
        outcome = outcomeOf(runner);
        landed  = endedAs(outcome, JobOutcome::Kind::Stopped);
    }
    CHECK(landed);
    CHECK(outcome && !outcome->shown());
    CHECK(status.step.load() >= 5 && status.step.load() < 150);
    CHECK(status.stage.load() != GenerationStage::Done);
    CHECK(!fs::exists(out));
    CHECK(previewEmpty(status));
    CHECK(!runner.busy() && !runner.stopAsked());

    // The next job is not stopped by the one before and gives the image of
    // before the stop.
    const fs::path after = in.tmp / "after.png";
    CHECK(postGeneration(runner, service, windowJob(in.toy, after, 7).job));
    CHECK(endedAs(outcomeOf(runner), JobOutcome::Kind::Done));
    CHECK(samePixels(pixels(after), pixels(reference)));
}

void testJobFailed(const Given& in) {
    sd::Pipeline            pipeline;
    const GenerationService service(pipeline);
    jobs::Runner            runner;
    JobStatus&              status = runner.status();

    const fs::path reference = in.tmp / "reference.png";
    CHECK(postGeneration(runner, service, windowJob(in.toy, reference, 7).job));
    CHECK(endedAs(outcomeOf(runner), JobOutcome::Kind::Done));

    // A model folder that is gone: Failed, under the banner's title, in the
    // app's words, as the user's own (Input); no file; nothing escapes the
    // worker.
    {
        const fs::path                  out     = in.tmp / "nowhere.png";
        CHECK(postGeneration(runner, service, windowJob(in.tmp / "nowhere", out, 7).job));
        const std::optional<JobOutcome> outcome = outcomeOf(runner);
        CHECK(endedAs(outcome, JobOutcome::Kind::Failed));
        if (outcome) {
            CHECK(outcome->shown() && outcome->title == JobOutcome::kFailedTitle);
            CHECK(outcome->message.find("Model folder not found") == 0);
            CHECK(outcome->cause == failure::Kind::Input);
        }
        CHECK(!fs::exists(out));
        CHECK(status.stage.load() != GenerationStage::Done);
        CHECK(previewEmpty(status));
        CHECK(!runner.busy());
    }

    // A full card (the toy UNet that asks for a tensor nothing can hold,
    // testCardFull): Failed, the card named as the cause, no file.
    {
        const fs::path full = copyOfToy(in, in.tmp / "full_model");
        fs::copy_file(in.toy.parent_path() / "toy_unet_full.onnx", full / "unet.onnx",
                      fs::copy_options::overwrite_existing);
        fs::remove(full / "unet.onnx.data");
        const fs::path                  out     = in.tmp / "full.png";
        CHECK(postGeneration(runner, service, windowJob(full, out, 7).job));
        const std::optional<JobOutcome> outcome = outcomeOf(runner);
        CHECK(endedAs(outcome, JobOutcome::Kind::Failed));
        if (outcome) {
            CHECK(outcome->title == JobOutcome::kFailedTitle);
            CHECK(outcome->message.find("Out of GPU memory") == 0);
            CHECK(outcome->cause == failure::Kind::CardFull);
        }
        CHECK(!fs::exists(out));
        CHECK(pipeline.inferenceFailureSeen());
    }

    // The worker takes the next job, which gives the image of before.
    const fs::path after = in.tmp / "after.png";
    CHECK(postGeneration(runner, service, windowJob(in.toy, after, 7).job));
    CHECK(endedAs(outcomeOf(runner), JobOutcome::Kind::Done));
    CHECK(samePixels(pixels(after), pixels(reference)));
}

void testSheetAndRecolour(const Given& in) {
    sd::Pipeline            pipeline;
    const GenerationService service(pipeline);
    jobs::Runner            runner;
    JobStatus&              status = runner.status();

    // Two images of the gallery, with their generation data.
    const fs::path a = in.tmp / "a.png", b = in.tmp / "b.png";
    CHECK(postGeneration(runner, service, windowJob(in.toy, a, 7).job));
    CHECK(endedAs(outcomeOf(runner), JobOutcome::Kind::Done));
    CHECK(postGeneration(runner, service, windowJob(in.toy, b, 8).job));
    CHECK(endedAs(outcomeOf(runner), JobOutcome::Kind::Done));

    const auto postSheet = [&](SheetJob job) {
        return runner.post({GenerationStage::Idle, 1, 1,
                            [job = std::move(job), &service](std::stop_token, GenerationProgress progress) {
                                return service.runSheet(job, progress);
                            }});
    };
    const auto postRecolour = [&](recolour::Request job) {
        return runner.post({GenerationStage::Idle, 1, 1,
                            [job = std::move(job), &service](std::stop_token, GenerationProgress progress) {
                                return service.runRecolour(job, progress);
                            }});
    };

    // A contact sheet of the two: Done, a file that reads, no generation data.
    {
        const fs::path sheet = in.tmp / "sheet.png";
        CHECK(postSheet({{a.string(), b.string()}, sheet.string()}));
        const std::optional<JobOutcome> outcome = outcomeOf(runner);
        CHECK(endedAs(outcome, JobOutcome::Kind::Done));
        CHECK(outcome && !outcome->shown());
        CHECK(status.stage.load() == GenerationStage::Done);
        CHECK(!pixels(sheet).empty());
        CHECK(!gallery::readRecord(sheet));
    }
    // Of one image: Failed, no file.
    {
        const fs::path sheet = in.tmp / "one.png";
        CHECK(postSheet({{a.string()}, sheet.string()}));
        const std::optional<JobOutcome> outcome = outcomeOf(runner);
        CHECK(endedAs(outcome, JobOutcome::Kind::Failed));
        CHECK(outcome && !outcome->message.empty());
        CHECK(status.stage.load() != GenerationStage::Done);
        CHECK(!fs::exists(sheet));
    }

    // A recolour of a square in the middle of `a`: Done, the square changed
    // and the corner not, the source's data with the recolour beside it.
    const cv::Mat source = pixels(a);
    recolour::Request recolour;
    recolour.sourcePath = a.string();
    recolour.maskW      = 256;
    recolour.maskH      = 256;
    constexpr std::size_t kSide = 256;
    recolour.maskGrey.assign(kSide * kSide, 0);
    for (std::size_t y = 96; y < 160; ++y)
        for (std::size_t x = 96; x < 160; ++x) recolour.maskGrey[y * kSide + x] = 255;
    recolour.colour = 0xff0000;
    {
        const fs::path out = in.tmp / "recoloured.png";
        recolour.outputPath = out.string();
        CHECK(postRecolour(recolour));
        const std::optional<JobOutcome> outcome = outcomeOf(runner);
        CHECK(endedAs(outcome, JobOutcome::Kind::Done));
        CHECK(outcome && !outcome->shown());
        CHECK(status.stage.load() == GenerationStage::Done);
        const cv::Mat changed = pixels(out);
        CHECK(changed.cols == 256 && changed.rows == 256);
        if (changed.size() == source.size()) {
            CHECK(changed.at<cv::Vec3b>(0, 0) == source.at<cv::Vec3b>(0, 0));
            CHECK(changed.at<cv::Vec3b>(128, 128) != source.at<cv::Vec3b>(128, 128));
        }
        const auto record = gallery::readRecord(out);
        CHECK(record.has_value());
        if (record) {
            CHECK(record->recolour.enabled && record->recolour.source == "a.png");
            CHECK(record->recolour.colour == "ff0000");
            CHECK(record->seed == 7 && record->modelId == "toy");
        }
    }
    // Nothing painted: Failed, as the user's own (Input), no file.
    {
        const fs::path out = in.tmp / "unpainted.png";
        recolour.outputPath = out.string();
        recolour.maskGrey.assign(kSide * kSide, 0);
        CHECK(postRecolour(recolour));
        const std::optional<JobOutcome> outcome = outcomeOf(runner);
        CHECK(endedAs(outcome, JobOutcome::Kind::Failed));
        if (outcome) {
            CHECK(outcome->message.find("Nothing is painted") == 0);
            CHECK(outcome->cause == failure::Kind::Input);
        }
        CHECK(!fs::exists(out));
    }
}
