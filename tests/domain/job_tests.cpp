#include "TestSupport.hpp"

#include "job/DetailJobBuilder.hpp"
#include "job/GenerationJobBuilder.hpp"
#include "job/JobRunner.hpp"
#include "job/JobStatus.hpp"
#include "command/CommandTable.hpp"
#include "create/ImageStrip.hpp"
#include "create/RunChoices.hpp"
#include "job/SharpenJobBuilder.hpp"
#include "job/VaryJobBuilder.hpp"
#include "job/WaitingLine.hpp"
#include "upscale/UpscaleFactor.hpp"
#include "job/RunProgress.hpp"
#include "sampling/SdSampler.hpp"
#include "sheet/SheetLayout.hpp"
#include "notice/NoticeList.hpp"
#include "colour/ColourPick.hpp"
#include "slider/SliderValue.hpp"
#include "job/RunJob.hpp"
#include "job/Task.hpp"
#include "failure/Notes.hpp"
#include "gallery/OutputGallery.hpp"
#include "gallery/RecordNote.hpp"
#include "prompt/PromptCompiler.hpp"
#include "prompt/PromptParser.hpp"
#include "platform/Subprocess.hpp"
#include "size/ImageSize.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

// From the Generate screen to the job: the rules applied where a job is built.
void testJobBuilder() {
    using jobbuilder::build;
    using jobbuilder::Request;

    // ── The seed ──────────────────────────────────────────────────────────────
    {
        using jobbuilder::resolveSeed;
        const std::int64_t fresh = 777;
        // Locked with a value: that value, and nothing to write back.
        CHECK(resolveSeed(true, "42", fresh).value == 42 && !resolveSeed(true, "42", fresh).drawn);
        CHECK(resolveSeed(true, "0", fresh).value == 0 && !resolveSeed(true, "0", fresh).drawn);
        CHECK(resolveSeed(true, "9223372036854775807", fresh).value == INT64_MAX);
        // Not locked: a new seed whatever the field shows (the seed of the run before).
        CHECK(resolveSeed(false, "42", fresh).value == fresh && resolveSeed(false, "42", fresh).drawn);
        // Locked on something that is not a usable seed: a new one, to be written back.
        for (const char* text : {"", "-5", "abc", "99999999999999999999999"}) {
            const jobbuilder::Seed s = resolveSeed(true, text, fresh);
            CHECK(s.value == fresh && s.drawn);
        }
    }

    // A model that can do everything, a plain request.
    const auto base = [] {
        Request r;
        r.typedPrompt    = PromptParser::parse("a cat", "blurry");
        r.outputPath     = "out/img_1.png";
        r.modelDir       = "models/imported/m";
        r.modelId        = "m";
        r.modelName      = "Model M";
        r.modelType      = ModelType::SD15;
        r.capabilities   = {true, true, true, true};
        r.panel.numSteps = 25;
        r.freshSeed      = 1234;
        return r;
    };

    // ── What is carried over as it is ─────────────────────────────────────────
    {
        Request r = base();
        r.seedLocked = true;
        r.seedText   = "42";
        r.control.modelDir = "controlnet/canny";
        r.control.strength = 0.8f;
        r.detectorDir      = "detectors";
        const jobbuilder::Built b = build(r);
        CHECK(b.job.prompt == "a cat" && b.job.negativePrompt == "blurry");
        CHECK(b.job.outputPath == "out/img_1.png" && b.job.modelDir == "models/imported/m");
        CHECK(b.job.params.numSteps == 25);
        CHECK(b.job.params.seed == 42 && b.seed.value == 42 && !b.seed.drawn);
        CHECK(b.job.params.source && b.job.params.source->modelId == "m"
              && b.job.params.source->modelName == "Model M");
        CHECK(b.job.params.control.modelDir == "controlnet/canny" && b.job.params.control.strength == 0.8f
              && b.job.params.control.detectorDir == "detectors");
    }
    // The prompt: compiled with the model's boosters (prompt::compileForRun),
    // one not added twice; the image's data keeps it as typed.
    {
        Request r = base();
        r.typedPrompt = PromptParser::parse("a cat, (red cape:1.3), masterpiece", "blurry, (lowres:1.2)");
        r.boosters    = {"masterpiece", "best quality"};
        const jobbuilder::Built b = build(r);
        CHECK(b.job.prompt == "a cat, (red cape:1.3), masterpiece, best quality");
        CHECK(b.job.negativePrompt == "blurry, (lowres:1.2)");
        CHECK(b.job.params.source
              && PromptCompiler::compile(b.job.params.source->prompt, ModelType::SD15)
                     == "a cat, (red cape:1.3), masterpiece");
    }
    {
        const jobbuilder::Built b = build(base());   // no lock: the fresh seed
        CHECK(b.job.params.seed == 1234 && b.seed.drawn);
    }

    // ── The size ──────────────────────────────────────────────────────────────
    {
        Request r = base();
        r.panel.width = 700; r.panel.height = 500;
        const imagesize::Size want = imagesize::effective({700, 500}, ModelType::SD15);
        jobbuilder::Built b = build(r);
        CHECK(b.job.params.width == want.w && b.job.params.height == want.h);
        CHECK(want.w % imagesize::kStep == 0 && want.h % imagesize::kStep == 0);

        // Nothing asked: the family's own, said in full.
        r.panel.width = r.panel.height = 0;
        b = build(r);
        CHECK(b.job.params.width == imagesize::native(ModelType::SD15).w);
        r.modelType = ModelType::SDXL;
        b = build(r);
        CHECK(b.job.params.width == imagesize::native(ModelType::SDXL).w
              && b.job.params.height == imagesize::native(ModelType::SDXL).h);

        // An Edit asks for none (the pipeline takes the source's).
        r = base();
        r.panel.width = 768; r.panel.height = 512;
        r.panel.initImagePath = "out/source.png";
        b = build(r);
        CHECK(b.job.params.width == 0 && b.job.params.height == 0);

        // A model with one size neither.
        r = base();
        r.panel.width = 768; r.panel.height = 512;
        r.capabilities.hiresCapable = false;
        b = build(r);
        CHECK(b.job.params.width == 0 && b.job.params.height == 0);
    }

    // ── The mask: only with an Edit source ────────────────────────────────────
    {
        const std::vector<std::uint8_t> grey = {0, 255, 255, 0};
        Request r = base();
        r.maskGrey = &grey; r.maskW = 2; r.maskH = 2;
        CHECK(build(r).job.params.maskGrey.empty() && build(r).job.params.maskW == 0);
        r.panel.initImagePath = "out/source.png";
        const jobbuilder::Built b = build(r);
        CHECK(b.job.params.maskGrey == grey && b.job.params.maskW == 2 && b.job.params.maskH == 2);
        r.maskGrey = nullptr;
        CHECK(build(r).job.params.maskGrey.empty());
    }

    // ── An extension: only with an Edit source, on a model that takes other sizes
    {
        Request r = base();
        r.capabilities.hiresCapable = r.capabilities.pixelHiresCapable = true;
        r.panel.extend = {.right = 256};
        CHECK(!build(r).job.params.extend.any());              // no source: stale state
        r.panel.initImagePath = "out/source.png";
        CHECK((build(r).job.params.extend == outpaint::Sides{0, 0, 256, 0}));
        r.capabilities.pixelHiresCapable = false;              // a VAE encoder of one size
        CHECK(!build(r).job.params.extend.any());
        r.capabilities.pixelHiresCapable = true;
        r.capabilities.hiresCapable = false;                   // a UNet of one size
        CHECK(!build(r).job.params.extend.any());
    }

    // ── LoRAs: none on a model that cannot take them ──────────────────────────
    {
        Request r = base();
        r.loras = {{"a.safetensors", 0.5f}};
        CHECK(build(r).job.params.loras == r.loras);
        r.capabilities.loraCompatible = false;
        const jobbuilder::Built b = build(r);
        CHECK(b.job.params.loras.empty());
    }

    // ── The hires mode the model can run ──────────────────────────────────────
    {
        upscale::UpscalerInfo up;
        up.id = "realesrgan";
        const auto mode = [&](UpscaleMode asked, bool pixelCapable, bool withUpscaler, bool enabled = true) {
            Request r = base();
            r.panel.hires.enabled = enabled;
            r.panel.hires.mode    = asked;
            r.capabilities.pixelHiresCapable = pixelCapable;
            if (withUpscaler) { r.hiresUpscaler = &up; r.upscalerOnCpu = true; }
            return build(r).job.params.hires;
        };
        // A VAE encoder of a fixed size: Latent, whatever was asked.
        CHECK(mode(UpscaleMode::Pixel, false, false).mode == UpscaleMode::Latent);
        CHECK(mode(UpscaleMode::Upscaler, false, true).mode == UpscaleMode::Latent);
        CHECK(mode(UpscaleMode::Latent, false, false).mode == UpscaleMode::Latent);
        // A capable model: as asked; Upscaler takes the upscaler and where it runs.
        CHECK(mode(UpscaleMode::Pixel, true, false).mode == UpscaleMode::Pixel);
        CHECK(mode(UpscaleMode::Latent, true, true).mode == UpscaleMode::Latent);
        const HiresConfig withUp = mode(UpscaleMode::Upscaler, true, true);
        CHECK(withUp.mode == UpscaleMode::Upscaler && withUp.upscaler.id == "realesrgan" && withUp.upscalerOnCpu);
        // Upscaler with none (not installed, or "Pixel this time"): the plain resize.
        const HiresConfig without = mode(UpscaleMode::Upscaler, true, false);
        CHECK(without.mode == UpscaleMode::Pixel && without.upscaler.id.empty() && !without.upscalerOnCpu);
        // An Edit: no hires pass, whatever the model can run; the mode is kept.
        {
            Request r = base();
            r.panel.hires.enabled = true;
            r.panel.hires.mode    = UpscaleMode::Pixel;
            r.capabilities.pixelHiresCapable = true;
            CHECK(build(r).job.params.hires.enabled);
            r.panel.initImagePath = "source.png";
            const HiresConfig edited = build(r).job.params.hires;
            CHECK(!edited.enabled && edited.mode == UpscaleMode::Pixel);
        }
        // Hires off: the settings are left as they are (they are inert).
        CHECK(mode(UpscaleMode::Upscaler, false, false, /*enabled=*/false).mode == UpscaleMode::Upscaler);
    }

    // ── What the command line gives that the window does not ─────────────────
    {
        // The strings an image recorded, as they are; the typed prompt stays
        // the image's data.
        Request r = base();
        r.givenPrompt   = "a fox,  (forest:1.300)";
        r.givenNegative = "lowres,,";
        r.boosters      = {"masterpiece"};
        jobbuilder::Built b = build(r);
        CHECK(b.job.prompt == "a fox,  (forest:1.300)" && b.job.negativePrompt == "lowres,,");
        CHECK(b.job.params.source && b.job.params.source->modelId == "m");
        // No generation data.
        r = base();
        r.generationData = false;
        CHECK(!build(r).job.params.source);
        // LoRAs as given on a model that says no.
        r.loras = {{"a.safetensors", 0.5f}};
        r.capabilities.loraCompatible = false;
        r.lorasAsGiven = true;
        b = build(r);
        CHECK(b.job.params.loras == r.loras && b.changed.empty());
        // Regions as rectangles, with the weight of the prompt alone; the card wins when on.
        r = base();
        r.givenRegions    = {{0.0f, 0.0f, 0.5f, 1.0f, "a cat"}, {0.5f, 0.0f, 1.0f, 1.0f, "a dog"}};
        r.givenRegionBase = 0.3f;
        b = build(r);
        CHECK(b.job.params.regions == r.givenRegions && b.job.params.regionBase == 0.3f);
        r.regionsOn = true;
        b = build(r);
        CHECK(b.job.params.regions.empty() && b.job.params.regionBase == 0.0f);   // a card without text
        // A mask in a file: with an Edit source only.
        r = base();
        r.maskPath = "mask.png";
        b = build(r);
        CHECK(b.job.params.maskPath.empty() && b.changed.size() == 1);
        r.panel.initImagePath = "source.png";
        CHECK(build(r).job.params.maskPath == "mask.png");
    }

    // ── What the rules changed of what was asked, said ────────────────────────
    {
        const auto has = [](const jobbuilder::Built& b, const std::string& start) {
            return std::any_of(b.changed.begin(), b.changed.end(),
                               [&](const std::string& c) { return c.rfind(start, 0) == 0; });
        };
        // Nothing changed: nothing said.
        Request r = base();
        r.panel.width = 512; r.panel.height = 768;
        CHECK(build(r).changed.empty());
        r.panel.width = r.panel.height = 0;
        CHECK(build(r).changed.empty());
        // A size rounded.
        r.panel.width = 700; r.panel.height = 500;
        CHECK(has(build(r), "size 700x500 run at "));
        // An Edit: no size asked, no hires pass.
        r = base();
        r.panel.width = 768; r.panel.height = 512;
        r.panel.initImagePath = "source.png";
        r.panel.hires.enabled = true;
        jobbuilder::Built b = build(r);
        CHECK(has(b, "size 768x512 not used: an Edit") && has(b, "hires pass off: an Edit") && b.changed.size() == 2);
        // A model of one size.
        r = base();
        r.panel.width = 768; r.panel.height = 512;
        r.capabilities.hiresCapable = false;
        CHECK(has(build(r), "size 768x512 not used: this model's UNet"));
        // An extension without a source, and on a model that cannot extend.
        r = base();
        r.panel.extend = {.right = 256};
        CHECK(has(build(r), "extension not used: it needs an Edit"));
        r.panel.initImagePath = "source.png";
        r.capabilities.pixelHiresCapable = false;
        CHECK(has(build(r), "extension not used: this model"));
        // LoRAs on a model that says no.
        r = base();
        r.loras = {{"a.safetensors", 0.5f}};
        r.capabilities.loraCompatible = false;
        CHECK(has(build(r), "LoRAs not applied"));
        // The hires mode.
        r = base();
        r.panel.hires.enabled = true;
        r.panel.hires.mode    = UpscaleMode::Pixel;
        r.capabilities.pixelHiresCapable = false;
        CHECK(has(build(r), "hires mode latent"));
        r.capabilities.pixelHiresCapable = true;
        r.panel.hires.mode = UpscaleMode::Upscaler;
        CHECK(has(build(r), "hires mode pixel"));

        // The mode the job runs is the one the panel shows (imagesize::hiresRun).
        const upscale::UpscalerInfo upscaler{};
        for (const bool pixel : {false, true})
            for (const bool installed : {false, true})
                for (const UpscaleMode mode : {UpscaleMode::Pixel, UpscaleMode::Latent, UpscaleMode::Upscaler}) {
                    r = base();
                    r.panel.hires.enabled = true;
                    r.panel.hires.mode    = mode;
                    r.capabilities.pixelHiresCapable = pixel;
                    r.hiresUpscaler = installed ? &upscaler : nullptr;
                    imagesize::HiresInput in;
                    in.enabled = true;
                    in.mode    = mode;
                    in.capable = jobbuilder::capableOf(r.capabilities);
                    in.upscalerInstalled = installed;
                    CHECK(build(r).job.params.hires.mode == imagesize::hiresRun(in).mode);
                }
    }

    // ── A record's values bounded (audit X2) ──────────────────────────────────
    {
        const auto count = [](const jobbuilder::Built& b, const std::string& start) {
            return std::count_if(b.changed.begin(), b.changed.end(),
                                 [&](const std::string& c) { return c.rfind(start, 0) == 0; });
        };
        Request r = base();
        // The window's ends and the bounds themselves: nothing said.
        for (int steps : {1, 50, jobbuilder::kMaxSteps}) {
            r.panel.numSteps = steps;
            CHECK(build(r).job.params.numSteps == steps && build(r).changed.empty());
        }
        r.panel.guidanceScale = jobbuilder::kMaxCfg;
        r.panel.cfgRescale    = 1.0f;
        r.panel.hires.steps   = 0;
        CHECK(build(r).changed.empty());

        // "Steps: 100000" and the others out of their ranges: run at the end, each said.
        r.panel.numSteps              = 100000;
        r.panel.guidanceScale         = 500.0f;
        r.panel.negativeGuidanceScale = -3.0f;
        r.panel.cfgRescale            = 7.0f;
        r.panel.hires.steps           = 9999;
        r.panel.hires.strength        = 2.5f;
        const jobbuilder::Built b = build(r);
        CHECK(b.job.params.numSteps == jobbuilder::kMaxSteps);
        CHECK(b.job.params.guidanceScale == jobbuilder::kMaxCfg);
        CHECK(b.job.params.negativeGuidanceScale == 0.0f);
        CHECK(b.job.params.cfgRescale == 1.0f);
        CHECK(b.job.params.hires.steps == jobbuilder::kMaxSteps);
        CHECK(b.job.params.hires.strength == 1.0f);
        CHECK(b.changed.size() == 6);
        CHECK(count(b, "steps 100000 run at 150: from 1 to 150") == 1);
        CHECK(count(b, "CFG scale 500 run at 30: from 0 to 30") == 1);
        CHECK(count(b, "negative CFG scale -3 run at 0") == 1);
        CHECK(count(b, "hires strength 2.5 run at 1") == 1);
        r.panel.numSteps = 0;
        CHECK(build(r).job.params.numSteps == 1);
        // Not a number: the lower end.
        r.panel.guidanceScale = std::numeric_limits<float>::quiet_NaN();
        CHECK(build(r).job.params.guidanceScale == 0.0f);
    }
}

// The state of the job the Generate screen runs, shared by the worker and the
// window (JobStatus).
void testJobStatus() {
    // ── begin: every counter at its start, the stage given, no banner ────────
    {
        JobStatus s;
        s.step.store(17);
        s.stepTotal.store(40);
        s.image.store(3);
        s.imageTotal.store(4);
        s.stage.store(GenerationStage::Denoising);
        s.fail("out of memory");
        s.begin(GenerationStage::DetectingFaces, 0, 0);
        CHECK(s.step.load() == 0 && s.stepTotal.load() == 0);
        CHECK(s.image.load() == 0 && s.imageTotal.load() == 0);
        CHECK(s.stage.load() == GenerationStage::DetectingFaces);
        CHECK(!s.outcome().shown());
        s.begin(GenerationStage::Idle, 1, 4);
        CHECK(s.image.load() == 1 && s.imageTotal.load() == 4);
    }

    // ── the listener: told at each write of a counter or of the stage and at
    // the run's end, not at a finish that is no longer the latest run's; a
    // status without one is written as before ────────────────────────────────
    {
        JobStatus s;
        int told = 0;
        s.onChange([&told] { ++told; });
        const GenerationProgress p = s.progress();
        p.stage->store(GenerationStage::Denoising);
        p.step->store(1);
        p.step->fetch_add(1);
        CHECK(told == 3 && s.step.load() == 2);
        p.currentImage->store(2);
        p.imageTotal->store(4);
        p.stepTotal->store(9);
        CHECK(told == 6);
        const int old    = s.start();
        const int latest = s.start();
        s.finish(old, JobOutcome::done());
        CHECK(told == 6);
        s.finish(latest, JobOutcome::done());
        CHECK(told == 7 && s.finished());
        s.onChange(nullptr);
        p.step->store(5);
        CHECK(told == 7 && s.step.load() == 5);
    }

    // ── progress: every pointer is this status's own ─────────────────────────
    {
        JobStatus s;
        const GenerationProgress p = s.progress();
        CHECK(p.step == &s.step && p.stepTotal == &s.stepTotal);
        CHECK(p.currentImage == &s.image && p.imageTotal == &s.imageTotal);
        CHECK(p.stage == &s.stage && p.preview == &s.preview);
    }

    // ── The outcome: a failure, nothing to show, cleared ─────────────────────
    {
        JobStatus s;
        CHECK(!s.outcome().shown());
        s.fail("Output directory is not usable");
        JobOutcome o = s.outcome();
        CHECK(o.kind == JobOutcome::Kind::Failed && o.shown());
        CHECK(o.title == JobStatus::kFailedTitle && o.message == "Output directory is not usable");
        // Nothing to show is a banner too, under its own title.
        s.finish(s.start(), JobOutcome::nothing("Nothing to detail", "No face was found in this image."));
        o = s.outcome();
        CHECK(o.kind == JobOutcome::Kind::Nothing && o.shown());
        CHECK(o.title == "Nothing to detail" && o.message == "No face was found in this image.");
        // A failure after it takes the failure's title back.
        s.fail("x");
        CHECK(s.outcome().title == JobStatus::kFailedTitle);
        s.clearOutcome();
        o = s.outcome();
        CHECK(!o.shown() && o.title.empty() && o.message.empty());
    }

    // ── The run's end: only the latest run marks the job finished ────────────
    {
        JobStatus s;
        CHECK(!s.finished());
        const int first = s.start();
        CHECK(!s.finished());
        s.finish(first, JobOutcome::done());
        CHECK(s.finished());
        CHECK(s.outcome().kind == JobOutcome::Kind::Done && !s.outcome().shown());
        s.clearFinished();
        CHECK(!s.finished());
        // A run whose finish comes after a newer start: the newer one is still running.
        const int old = s.start();
        const int latest = s.start();
        CHECK(latest != old);
        s.finish(old, JobOutcome::failed("the old run's error"));
        CHECK(!s.finished());
        CHECK(!s.outcome().shown());   // nor is its outcome the newer run's
        s.finish(latest, JobOutcome::stopped());
        CHECK(s.finished());
        CHECK(s.outcome().kind == JobOutcome::Kind::Stopped && !s.outcome().shown());
        // start clears a finished flag left set.
        s.start();
        CHECK(!s.finished());
    }

    // ── The outcome written by one thread while another reads it ─────────────
    // Each read is one whole outcome, never a title of one and a text of the
    // other (the race of the shared error text). Worth running under TSan.
    {
        JobStatus s;
        const std::string longText(200, 'x');
        std::atomic<bool> stop{false};
        std::thread writer([&] {
            for (int i = 0; i < 20000 && !stop.load(); ++i) {
                if (i % 2) s.fail(longText);
                else       s.finish(s.start(), JobOutcome::nothing("Nothing to detail", "short"));
            }
        });
        int mixed = 0;
        for (int i = 0; i < 20000; ++i) {
            const JobOutcome o = s.outcome();
            if (o.kind == JobOutcome::Kind::Failed
                && (o.title != JobStatus::kFailedTitle || o.message != longText)) ++mixed;
            if (o.kind == JobOutcome::Kind::Nothing
                && (o.title != "Nothing to detail" || o.message != "short")) ++mixed;
        }
        stop.store(true);
        writer.join();
        CHECK(mixed == 0);
    }
}

// A failure and its two ways of travelling (failure::Failure, Error, Result).
void testFailure() {
    using failure::Failure;
    using failure::Kind;
    using failure::Result;

    // The log's text: the detail only when it says more.
    CHECK((Failure{Kind::Other, "no room", ""}).logText() == "no room");
    CHECK((Failure{Kind::Other, "no room", "no room"}).logText() == "no room");
    CHECK((Failure{Kind::Input, "no room", "errno 28"}).logText() == "no room (errno 28)");
    CHECK(Failure{}.kind == Kind::Other);

    // Thrown: what() is the user's text, and of() gives the failure back.
    {
        const failure::Error error(failure::input("The file cannot be read.", "open: errno 13"));
        CHECK(std::string(error.what()) == "The file cannot be read.");
        const std::exception& asBase = error;
        const Failure f = failure::of(asBase);
        CHECK(f.kind == Kind::Input && f.userText == "The file cannot be read." && f.detail == "open: errno 13");
    }
    // Anything else: only its text is known.
    {
        const Failure f = failure::of(std::runtime_error("boom"));
        CHECK(f.kind == Kind::Other && f.userText == "boom" && f.detail.empty());
        const Failure u = failure::unknown("Unknown error. See log for details.");
        CHECK(u.userText == "Unknown error. See log for details." && u.detail == "unknown error");
    }
    // A result: the value, or why there is none.
    {
        const Result<int> good = 3;
        CHECK(good.ok() && good && good.value() == 3);
        const Result<int> bad = failure::input("not a number");
        CHECK(!bad.ok() && !bad && bad.failure().kind == Kind::Input && bad.failure().userText == "not a number");
        CHECK(Result<int>(4).orThrow() == 4);
        std::string said;
        try {
            (void)Result<int>(failure::input("not a number", "\"x\"")).orThrow();
        } catch (const failure::Error& e) {
            said = e.failure().logText();
        }
        CHECK(said == "not a number (\"x\")");
        // A text as the value is not taken for a failure.
        const Result<std::string> text = std::string("fine");
        CHECK(text.ok() && text.value() == "fine");
    }
    {
        const Result<void> done;
        CHECK(done.ok() && done);
        const Result<void> notDone = failure::other("the folder could not be made");
        CHECK(!notDone.ok() && notDone.failure().userText == "the folder could not be made");
        bool threw = false;
        try {
            Result<void>(failure::other("x")).orThrow();
        } catch (const failure::Error&) {
            threw = true;
        }
        CHECK(threw);
        Result<void>().orThrow();
    }
}

// What every job of GenerationService does around its work (jobs::runJob),
// with stand-in jobs.
void testRunJob() {
    const jobs::JobNames names{"Stand-in", "Unknown error during the stand-in. See log for details."};
    // A status whose preview holds a frame, at the stage `stage`.
    const auto fresh = [](JobStatus& s, GenerationStage stage) {
        s.begin(stage, 1, 1);
        preview::Frame frame;
        frame.w = 1;
        frame.h = 1;
        frame.rgba = {1, 2, 3, 255};
        s.preview.put(frame);
    };
    // Whether the preview was emptied: the frame given now is an empty one.
    const auto previewCleared = [](JobStatus& s) {
        preview::Frame frame;
        unsigned seen = 0;
        return s.preview.take(frame, seen) && frame.empty();
    };

    // Done: the stage becomes Done.
    {
        JobStatus s;
        fresh(s, GenerationStage::Denoising);
        const JobOutcome o = jobs::runJob(names, s.progress(), [] { return JobOutcome::done(); });
        CHECK(o.kind == JobOutcome::Kind::Done && !o.shown());
        CHECK(s.stage.load() == GenerationStage::Done);
        CHECK(previewCleared(s));
    }
    // Done with notes: still Done (the stage, what the window does with the
    // file), and shown in the banner under the notes' title. No note is the
    // plain done. The notes are taken once.
    {
        JobStatus s;
        fresh(s, GenerationStage::Denoising);
        failure::Notes notes;
        CHECK(notes.take().empty());
        gallery::recordNotWritten("/out/dir/a_1.png", gallery::kUnexpectedPngLayout, &notes);
        gallery::recordNotWritten("/out/dir/a_2.png", "disk", &notes);
        gallery::recordNotWritten("/out/dir/a_3.png", "disk", nullptr);   // no one to tell: the log only
        const JobOutcome o = jobs::runJob(names, s.progress(), [&] { return JobOutcome::done(notes.take()); });
        CHECK(o.kind == JobOutcome::Kind::Done && o.shown());
        CHECK(o.title == JobOutcome::kNotedTitle);
        CHECK(o.message == gallery::recordNotWrittenText("a_1.png") + " " + gallery::recordNotWrittenText("a_2.png"));
        CHECK(o.message.find("/out/dir") == std::string::npos && o.message.find("a_3") == std::string::npos);
        CHECK(s.stage.load() == GenerationStage::Done);
        CHECK(notes.take().empty());
        const JobOutcome plain = JobOutcome::done(notes.take());
        CHECK(plain.kind == JobOutcome::Kind::Done && !plain.shown() && plain.title.empty());
    }
    // Stopped and Nothing: the stage is left where the job was.
    {
        JobStatus s;
        fresh(s, GenerationStage::Denoising);
        const JobOutcome o = jobs::runJob(names, s.progress(), [] { return JobOutcome::stopped(); });
        CHECK(o.kind == JobOutcome::Kind::Stopped && !o.shown());
        CHECK(s.stage.load() == GenerationStage::Denoising);
        CHECK(previewCleared(s));
    }
    {
        JobStatus s;
        fresh(s, GenerationStage::DetectingFaces);
        const JobOutcome o = jobs::runJob(names, s.progress(),
            [] { return JobOutcome::nothing("Nothing to detail", "No face was found in this image."); });
        CHECK(o.kind == JobOutcome::Kind::Nothing && o.shown());
        CHECK(o.title == "Nothing to detail" && o.message == "No face was found in this image.");
        CHECK(s.stage.load() == GenerationStage::DetectingFaces);
        CHECK(previewCleared(s));
    }
    // A std::exception: Failed, with its text, under the failure's title.
    {
        JobStatus s;
        fresh(s, GenerationStage::LoadingModel);
        const JobOutcome o = jobs::runJob(names, s.progress(), []() -> JobOutcome {
            throw std::runtime_error("the model folder has no unet.onnx");
        });
        CHECK(o.kind == JobOutcome::Kind::Failed && o.shown());
        CHECK(o.title == JobOutcome::kFailedTitle && o.message == "the model folder has no unet.onnx");
        CHECK(o.cause == failure::Kind::Other && o.detail.empty());
        CHECK(s.stage.load() == GenerationStage::LoadingModel);
        CHECK(previewCleared(s));
    }
    // A failure::Error: the banner has the user's text, the outcome keeps what
    // the failure was and its detail.
    {
        JobStatus s;
        fresh(s, GenerationStage::Denoising);
        const JobOutcome o = jobs::runJob(names, s.progress(), []() -> JobOutcome {
            throw failure::Error({failure::Kind::CardFull, "Out of GPU memory.", "ONNX Runtime: code 6"});
        });
        CHECK(o.kind == JobOutcome::Kind::Failed && o.title == JobOutcome::kFailedTitle);
        CHECK(o.message == "Out of GPU memory." && o.cause == failure::Kind::CardFull
              && o.detail == "ONNX Runtime: code 6");
    }
    // Anything else thrown: Failed, with the job's own text.
    {
        JobStatus s;
        fresh(s, GenerationStage::Denoising);
        const JobOutcome o = jobs::runJob(names, s.progress(), []() -> JobOutcome { throw 42; });
        CHECK(o.kind == JobOutcome::Kind::Failed);
        CHECK(o.message == "Unknown error during the stand-in. See log for details.");
        CHECK(previewCleared(s));
    }
    // No stage and no preview given (the Train screen's sheet gives only the
    // step): nothing is written through them.
    {
        GenerationProgress none;
        CHECK(jobs::runJob(names, none, [] { return JobOutcome::done(); }).kind == JobOutcome::Kind::Done);
        CHECK(jobs::runJob(names, none, []() -> JobOutcome { throw 1; }).kind == JobOutcome::Kind::Failed);
    }
}

// The one worker of the Generate screen (jobs::Runner), with stand-in jobs.
void testJobRunner() {
    using namespace std::chrono_literals;
    // The job's end, collected: waits up to 5 s for it.
    const auto collectWithin = [](jobs::Runner& r) -> std::optional<JobOutcome> {
        for (int i = 0; i < 500; ++i) {
            if (auto o = r.collect()) return o;
            std::this_thread::sleep_for(10ms);
        }
        return std::nullopt;
    };
    // A job that runs until it is stopped, saying it started.
    const auto untilStopped = [](std::atomic<bool>& started) {
        return [&started](std::stop_token st, GenerationProgress) {
            started.store(true);
            while (!st.stop_requested()) std::this_thread::sleep_for(1ms);
            return JobOutcome::stopped();
        };
    };

    // Nothing posted: not busy, nothing to collect, stop does nothing.
    {
        jobs::Runner r;
        CHECK(!r.busy() && !r.stopAsked());
        CHECK(!r.collect());
        r.stop();
        CHECK(!r.stopAsked());
        CHECK(!r.post({}));   // a job without work is refused
    }

    // A job done: the status starts where the job says, the work gets the
    // status's pointers, the outcome comes once and stays for the banner.
    {
        jobs::Runner r;
        r.status().fail("the banner of the job before");
        std::atomic<bool> pointersOk{false};
        std::atomic<bool> release{false};
        jobs::Runner* runner = &r;
        CHECK(r.post({GenerationStage::Upscaling, 1, 3,
                      [&](std::stop_token, GenerationProgress p) {
                          pointersOk.store(p.step == &runner->status().step
                                           && p.stage == &runner->status().stage
                                           && p.preview == &runner->status().preview);
                          while (!release.load()) std::this_thread::sleep_for(1ms);
                          return JobOutcome::done();
                      }}));
        CHECK(r.busy());
        CHECK(r.status().stage.load() == GenerationStage::Upscaling);
        CHECK(r.status().image.load() == 1 && r.status().imageTotal.load() == 3);
        CHECK(!r.status().outcome().shown());   // the banner of before is gone
        // Busy: a second job is refused and the first goes on.
        CHECK(!r.post({GenerationStage::Idle, 1, 1,
                       [](std::stop_token, GenerationProgress) { return JobOutcome::failed("second"); }}));
        CHECK(!r.collect());   // still running
        release.store(true);
        const std::optional<JobOutcome> o = collectWithin(r);
        CHECK(o && o->kind == JobOutcome::Kind::Done);
        CHECK(pointersOk.load());
        CHECK(!r.busy());
        CHECK(!r.collect());   // once
        CHECK(r.status().outcome().kind == JobOutcome::Kind::Done);
    }

    // Stopped during the job: stopAsked until it is collected, then Stopped.
    {
        jobs::Runner r;
        std::atomic<bool> started{false};
        CHECK(r.post({GenerationStage::Denoising, 1, 1, untilStopped(started)}));
        for (int i = 0; i < 500 && !started.load(); ++i) std::this_thread::sleep_for(1ms);
        CHECK(started.load());
        CHECK(!r.stopAsked());
        r.stop();
        CHECK(r.stopAsked() && r.busy());
        const std::optional<JobOutcome> o = collectWithin(r);
        CHECK(o && o->kind == JobOutcome::Kind::Stopped && !o->shown());
        CHECK(!r.stopAsked() && !r.busy());
        // The next job starts with no stop asked.
        CHECK(r.post({GenerationStage::Idle, 1, 1,
                      [](std::stop_token st, GenerationProgress) {
                          return st.stop_requested() ? JobOutcome::stopped() : JobOutcome::done();
                      }}));
        CHECK(!r.stopAsked());
        const std::optional<JobOutcome> next = collectWithin(r);
        CHECK(next && next->kind == JobOutcome::Kind::Done);
    }

    // Stopped before the work looks: it sees the stop at once.
    {
        jobs::Runner r;
        std::atomic<bool> go{false};
        CHECK(r.post({GenerationStage::Idle, 1, 1,
                      [&go](std::stop_token st, GenerationProgress) {
                          while (!go.load()) std::this_thread::sleep_for(1ms);
                          return st.stop_requested() ? JobOutcome::stopped() : JobOutcome::done();
                      }}));
        r.stop();
        go.store(true);
        const std::optional<JobOutcome> o = collectWithin(r);
        CHECK(o && o->kind == JobOutcome::Kind::Stopped);
    }

    // Failed and Nothing pass through, with their banner.
    {
        jobs::Runner r;
        CHECK(r.post({GenerationStage::Idle, 1, 1,
                      [](std::stop_token, GenerationProgress) { return JobOutcome::failed("out of memory"); }}));
        std::optional<JobOutcome> o = collectWithin(r);
        CHECK(o && o->kind == JobOutcome::Kind::Failed && o->message == "out of memory");
        CHECK(r.status().outcome().shown());
        CHECK(r.post({GenerationStage::DetectingFaces, 0, 0,
                      [](std::stop_token, GenerationProgress) {
                          return JobOutcome::nothing("Nothing to detail", "No face was found in this image.");
                      }}));
        o = collectWithin(r);
        CHECK(o && o->kind == JobOutcome::Kind::Nothing && o->title == "Nothing to detail");
    }

    // A job that throws all the same: Failed, never a terminate.
    {
        jobs::Runner r;
        CHECK(r.post({GenerationStage::Idle, 1, 1,
                      [](std::stop_token, GenerationProgress) -> JobOutcome { throw std::runtime_error("boom"); }}));
        std::optional<JobOutcome> o = collectWithin(r);
        CHECK(o && o->kind == JobOutcome::Kind::Failed && o->message == "boom");
        CHECK(r.post({GenerationStage::Idle, 1, 1,
                      [](std::stop_token, GenerationProgress) -> JobOutcome { throw 7; }}));
        o = collectWithin(r);
        CHECK(o && o->kind == JobOutcome::Kind::Failed);
    }

    // Destroyed while a job runs: the job is stopped and waited for.
    {
        std::atomic<bool> started{false};
        std::atomic<bool> ended{false};
        {
            jobs::Runner r;
            CHECK(r.post({GenerationStage::Idle, 1, 1,
                          [&](std::stop_token st, GenerationProgress) {
                              started.store(true);
                              while (!st.stop_requested()) std::this_thread::sleep_for(1ms);
                              ended.store(true);
                              return JobOutcome::stopped();
                          }}));
            for (int i = 0; i < 500 && !started.load(); ++i) std::this_thread::sleep_for(1ms);
        }
        CHECK(ended.load());
    }
}

// The thread of a training, an import, a change of the packages, a sheet
// (jobs::Task), with stand-in bodies and real processes.
void testTask() {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    const auto waitFor = [](const std::atomic<bool>& flag) {
        for (int i = 0; i < 5000 && !flag.load(); ++i) std::this_thread::sleep_for(1ms);
        return flag.load();
    };

    // Nothing started: cancel and wait do nothing, the flag is not left set
    // for the next body.
    {
        jobs::Task t;
        t.wait();
        t.cancel();
        CHECK(t.cancelRequested());
        std::atomic<bool> sawCancel{true};
        std::atomic<bool> ran{false};
        t.start([&](std::stop_token st) {
                    sawCancel.store(t.cancelRequested() || st.stop_requested());
                    ran.store(true);
                },
                [](const failure::Failure&) {});
        t.wait();
        CHECK(ran.load() && !sawCancel.load());
    }

    // cancel() during the body: the flag, the stop token, then a body after
    // it starts clean; start() waits for the body before it.
    {
        jobs::Task t;
        std::atomic<bool> started{false};
        std::atomic<bool> stopped{false};
        t.start([&](std::stop_token st) {
                    started.store(true);
                    while (!st.stop_requested()) std::this_thread::sleep_for(1ms);
                    stopped.store(t.cancelRequested());
                },
                [](const failure::Failure&) {});
        CHECK(waitFor(started));
        t.cancel();
        t.wait();
        CHECK(stopped.load());
        std::atomic<int> order{0};
        t.start([&](std::stop_token) { std::this_thread::sleep_for(20ms); order.store(1); },
                [](const failure::Failure&) {});
        t.start([&](std::stop_token) { order.store(order.load() == 1 ? 2 : -1); },
                [](const failure::Failure&) {});
        t.wait();
        CHECK(order.load() == 2);
    }

    // An exception out of the body goes to onEscape, on the task's thread.
    {
        jobs::Task  t;
        failure::Failure got;
        t.start([](std::stop_token) { throw std::runtime_error("disk full"); },
                [&](const failure::Failure& f) { got = f; });
        t.wait();
        CHECK(got.userText == "disk full" && got.kind == failure::Kind::Other);
        // A failure::Error arrives as it was thrown.
        t.start([](std::stop_token) { throw failure::Error(failure::input("no such file", "errno 2")); },
                [&](const failure::Failure& f) { got = f; });
        t.wait();
        CHECK(got.kind == failure::Kind::Input && got.userText == "no such file" && got.detail == "errno 2");
        t.start([](std::stop_token) { throw 3; }, [&](const failure::Failure& f) { got = f; });
        t.wait();
        CHECK(got.userText == "unknown error");
    }

#ifndef _WIN32   // the processes are sh, as in testSubprocessCancel
    // A process run through control(): cancel() kills it at once, not at
    // its next line (sleep prints nothing).
    {
        jobs::Task        t;
        std::atomic<bool> running{false};
        std::atomic<int>  code{0};
        t.start([&](std::stop_token) {
                    const RunControl control = t.control();
                    code.store(runToCompletion({"sh", "-c", "echo up; sleep 30"},
                                               [&](const std::string& line) {
                                                   if (line == "up") running.store(true);
                                               },
                                               control));
                },
                [](const failure::Failure&) {});
        CHECK(waitFor(running));
        const auto t0 = Clock::now();
        t.cancel();
        t.wait();
        CHECK(std::chrono::duration<double>(Clock::now() - t0).count() < 5.0);
        CHECK(code.load() == kRunCancelled);
    }

    // Cancelled before the process exists: it is never left running
    // (runToCompletion looks at the flag before and after the start, the hook
    // keeps the process for a cancel during it).
    {
        jobs::Task        t;
        std::atomic<bool> go{false};
        std::atomic<int>  code{0};
        std::atomic<bool> printed{false};
        t.start([&](std::stop_token) {
                    while (!go.load()) std::this_thread::sleep_for(1ms);
                    const RunControl control = t.control();
                    code.store(runToCompletion({"sh", "-c", "sleep 30; echo late"},
                                               [&](const std::string&) { printed.store(true); },
                                               control));
                },
                [](const failure::Failure&) {});
        t.cancel();
        go.store(true);
        const auto t0 = Clock::now();
        t.wait();
        CHECK(std::chrono::duration<double>(Clock::now() - t0).count() < 5.0);
        CHECK(!printed.load());
        CHECK(code.load() == kRunCancelled);
    }

    // Destroyed while a process runs: killed and waited for.
    {
        std::atomic<bool> running{false};
        std::atomic<bool> ended{false};
        const auto        t0 = Clock::now();
        {
            jobs::Task t;
            t.start([&](std::stop_token) {
                        const RunControl control = t.control();
                        runToCompletion({"sh", "-c", "echo up; sleep 30"},
                                        [&](const std::string& line) {
                                            if (line == "up") running.store(true);
                                        },
                                        control);
                        ended.store(true);
                    },
                    [](const failure::Failure&) {});
            CHECK(waitFor(running));
        }
        CHECK(ended.load());
        CHECK(std::chrono::duration<double>(Clock::now() - t0).count() < 5.0);
    }
#endif
}

// A Detail's request from an image's generation data (DetailJobBuilder.hpp):
// whether it is offered and why not, the model, the LoRAs by file name, the
// image's own prompts and settings.
void testDetailRequest() {
    using detail::Installed;
    using detail::requestFromRecord;

    Installed installed;
    installed.models = {{"m1", "/models/m1", true, true},
                        {"noenc", "/models/noenc", false, true},
                        {"nolora", "/models/nolora", true, false}};
    installed.loras  = {"/loras/style.safetensors", "/loras/kael.safetensors"};
    detect::DetectorInfo depth;
    depth.id   = "depth_one";
    depth.task = detect::Task::Depth;
    detect::DetectorInfo pose;
    pose.id   = "pose_one";
    pose.task = detect::Task::Pose;
    installed.detectors = {depth, pose};

    gallery::GenerationRecord record;
    record.modelId          = "m1";
    record.modelName        = "M one";
    record.compiledPrompt   = "a knight, masterpiece";
    record.compiledNegative = "blurry";
    record.steps            = 31;
    record.cfg              = 5.5f;
    record.seed             = 1234;
    record.loras            = {{"kael.safetensors", 0.7f}, {"C:\\loras\\style.safetensors", 1.0f}};

    // The image's own request.
    {
        const auto built = requestFromRecord(&record, installed, "/out/a.png", "/out/b.png");
        CHECK(built.ok() && built.whyNot().empty());
        CHECK(built.ours && built.detector && built.model && built.model->id == "m1");
        const sd::DetailRequest& r = built.request;
        CHECK(r.sourcePath == "/out/a.png" && r.outputPath == "/out/b.png" && r.modelDir == "/models/m1");
        CHECK(r.prompt == "a knight, masterpiece" && r.negativePrompt == "blurry");
        CHECK(r.params.numSteps == 31 && r.params.guidanceScale == 5.5f && r.params.seed == 1234);
        CHECK(r.detector.id == "pose_one");                  // the first pose detector, not the depth one
        CHECK(r.strength == sd::kDetailStrength && r.maxRegions == sd::kDetailMaxRegions);
        CHECK(r.params.loras.size() == 2);
        if (r.params.loras.size() == 2) {
            CHECK(r.params.loras[0] == (LoraEntry{"/loras/kael.safetensors", 0.7f}));
            CHECK(r.params.loras[1] == (LoraEntry{"/loras/style.safetensors", 1.0f}));   // by file name
        }
    }

    // Not offered, in the order the window says it.
    {
        CHECK(requestFromRecord(nullptr, installed).whyNot() == "This image has no settings of the app.");
        gallery::GenerationRecord other = record;
        other.otherTool.enabled = true;
        const auto notOurs = requestFromRecord(&other, installed);
        CHECK(!notOurs.ours && notOurs.whyNot() == "This image has no settings of the app.");
        CHECK(notOurs.request.prompt.empty() && notOurs.request.params.loras.empty());

        gallery::GenerationRecord gone = record;
        gone.modelId = "removed";
        const auto noModel = requestFromRecord(&gone, installed);
        CHECK(!noModel.model && noModel.whyNot() == "Its model is not installed: M one.");
        CHECK(noModel.request.modelDir.empty());

        gallery::GenerationRecord enc = record;
        enc.modelId = "noenc";
        CHECK(requestFromRecord(&enc, installed).whyNot() == "Its model has no VAE encoder: it cannot redraw a face.");

        Installed noPose = installed;
        noPose.detectors = {depth};
        const auto noDetector = requestFromRecord(&record, noPose);
        CHECK(!noDetector.detector && noDetector.whyNot() == "No pose detector is installed.");
        // The model comes before the detector.
        CHECK(requestFromRecord(&gone, noPose).whyNot() == "Its model is not installed: M one.");
    }

    // A LoRA of the image that is not in the folder.
    {
        gallery::GenerationRecord r = record;
        r.loras.push_back({"lost.safetensors", 0.5f});
        const auto built = requestFromRecord(&r, installed);
        CHECK(!built.ok());
        CHECK(built.missingLoras == std::vector<std::string>{"lost.safetensors"});
        CHECK(built.whyNot() == "Its LoRA is not in the folder: lost.safetensors.");
        CHECK(built.request.params.loras.size() == 2);       // the two that are there
    }

    // A model that takes no LoRA: the image's are left out, and not looked for.
    {
        gallery::GenerationRecord r = record;
        r.modelId = "nolora";
        r.loras.push_back({"lost.safetensors", 0.5f});
        const auto built = requestFromRecord(&r, installed);
        CHECK(built.ok() && built.lorasLeftOut && built.request.params.loras.empty());
        r.loras.clear();
        CHECK(!requestFromRecord(&r, installed).lorasLeftOut);
    }
}

// The notices of the window's frame (notice::List): an error stays, something
// done leaves by itself, the same notice is not shown twice; what was said is
// kept in a record, where the errors not seen yet are counted.
void testNotices() {
    using notice::Kind;
    using namespace std::chrono_literals;
    const notice::List::Clock::time_point t0{};
    const auto stays = notice::List::kDoneStays;
    const notice::List::Wall::time_point w0{};

    notice::List list;
    CHECK(list.shown().empty() && !list.nextExpiry() && !list.expire(t0));

    // An error stays whatever the time; a done one leaves when its time is over.
    const int error = list.post(Kind::Error, "Generation failed", "Out of memory.", t0, w0);
    const int done  = list.post(Kind::Done, "Saved without its generation data", "a.png", t0 + 1s, w0);
    CHECK(error != done && list.shown().size() == 2);
    CHECK(list.shown()[0].id == error && list.shown()[0].kind == Kind::Error && list.shown()[0].text == "Out of memory.");
    CHECK(list.nextExpiry() == t0 + 1s + stays);
    CHECK(!list.expire(t0 + stays));          // one second too early for the done one
    CHECK(list.shown().size() == 2);
    CHECK(list.expire(t0 + 1s + stays));
    CHECK(list.shown().size() == 1 && list.shown()[0].id == error);
    CHECK(!list.nextExpiry() && !list.expire(t0 + 100 * stays));
    CHECK(list.shown().size() == 1);

    // The same error again: the card that is there, not a second one. Another text: a second card.
    CHECK(list.post(Kind::Error, "Generation failed", "Out of memory.", t0 + 20s, w0) == error);
    CHECK(list.shown().size() == 1);
    const int other = list.post(Kind::Error, "Generation failed", "The model could not be loaded.", t0 + 20s, w0);
    CHECK(other != error && list.shown().size() == 2);

    // The same done notice again: its time is counted from the second post.
    // One that offers something is not the same as one that does not.
    {
        notice::List offers;
        const notice::Action undo{"frame.undodelete", "Undo"};
        const int one = offers.post(Kind::Done, "Image deleted", "", t0, w0, undo);
        CHECK(offers.post(Kind::Done, "Image deleted", "", t0 + 1s, w0, undo) == one);
        CHECK(offers.post(Kind::Done, "Image deleted", "", t0 + 1s, w0) != one);
        CHECK(offers.shown().front().action == undo && offers.shown().back().action.command.empty());
        // One that offers something stays longer.
        CHECK(offers.nextExpiry() == t0 + 1s + stays);
        CHECK(offers.expire(t0 + 1s + stays) && offers.shown().size() == 1 && offers.shown().front().id == one);
        CHECK(offers.nextExpiry() == t0 + 1s + notice::List::kActionStays);
        // Held under the mouse: none leaves; let go, a few seconds more.
        offers.hold(true, t0 + 5s);
        CHECK(!offers.nextExpiry() && !offers.expire(t0 + 60s) && offers.shown().size() == 1);
        offers.hold(false, t0 + 60s);
        CHECK(offers.nextExpiry() == t0 + 60s + notice::List::kAfterHold);
        CHECK(!offers.expire(t0 + 61s) && offers.expire(t0 + 60s + notice::List::kAfterHold));
    }
    const int note = list.post(Kind::Done, "Note", "x", t0 + 30s, w0);
    CHECK(list.post(Kind::Done, "Note", "x", t0 + 33s, w0) == note);
    CHECK(list.nextExpiry() == t0 + 33s + stays);
    CHECK(!list.expire(t0 + 30s + stays) && list.expire(t0 + 33s + stays));
    // The same words as an error are another notice.
    CHECK(list.post(Kind::Done, "Generation failed", "Out of memory.", t0 + 60s, w0) != error);

    // Close: once; an id that left is never given again.
    CHECK(list.close(error) && !list.close(error) && !list.close(done) && !list.close(9999));
    const int fresh = list.post(Kind::Error, "Generation failed", "Out of memory.", t0 + 70s, w0);
    CHECK(fresh != error && fresh > other);

    // The record: what was said stays after its card has left or was closed.
    notice::List log;
    CHECK(log.kept().empty() && log.unseenErrors() == 0 && !log.markSeen());
    const int failed = log.post(Kind::Error, "Generation failed", "Out of memory.", t0, w0 + 1s);
    const int saved  = log.post(Kind::Done, "Saved", "a.png", t0, w0 + 2s);
    CHECK(log.kept().size() == 2 && log.kept()[0].id == failed && log.kept()[1].id == saved);
    CHECK(log.kept()[0].kind == Kind::Error && log.kept()[0].text == "Out of memory." && log.kept()[0].at == w0 + 1s);
    CHECK(log.unseenErrors() == 1);       // a done one is not counted
    CHECK(log.close(failed) && log.expire(t0 + stays) && log.shown().empty());
    CHECK(log.kept().size() == 2 && log.unseenErrors() == 1);

    // Looked at: nothing is left to see, and nothing leaves the record.
    CHECK(log.markSeen() && !log.markSeen());
    CHECK(log.unseenErrors() == 0 && log.kept().size() == 2 && log.kept()[0].seen);

    // The same error after its card was closed: another entry, not seen.
    const int again = log.post(Kind::Error, "Generation failed", "Out of memory.", t0 + 10s, w0 + 10s);
    CHECK(again != failed && log.kept().size() == 3 && log.unseenErrors() == 1);
    // Said again while its card is shown: the same entry, at its new time, the latest.
    CHECK(log.markSeen());
    const int unlike = log.post(Kind::Error, "Generation failed", "No model.", t0 + 11s, w0 + 11s);
    CHECK(log.post(Kind::Error, "Generation failed", "Out of memory.", t0 + 12s, w0 + 12s) == again);
    CHECK(log.kept().size() == 4 && log.kept().back().id == again && log.kept().back().at == w0 + 12s);
    CHECK(log.kept()[2].id == unlike && log.unseenErrors() == 2);

    // No more than kKeptMax: the oldest go.
    for (std::size_t i = 0; i < notice::List::kKeptMax; ++i)
        log.post(Kind::Done, "Note", std::to_string(i), t0 + 20s, w0 + 20s);
    CHECK(log.kept().size() == notice::List::kKeptMax && log.kept().front().text == "0");
    CHECK(log.unseenErrors() == 0);

    // What a notice offers stays in the record, on the latest that offers it.
    notice::List undo;
    const notice::Action back{"frame.undodelete", "Undo"};
    undo.post(Kind::Done, "Image deleted", "", t0, w0, back);
    CHECK(undo.expire(t0 + notice::List::kActionStays) && undo.kept().size() == 1 && undo.kept()[0].action == back);
    undo.post(Kind::Done, "Image copied", "", t0 + 10s, w0 + 10s);
    CHECK(undo.kept()[0].action == back && undo.kept()[1].action == notice::Action{});
    undo.post(Kind::Done, "Image deleted", "", t0 + 20s, w0 + 20s, back);
    CHECK(undo.kept().size() == 3 && undo.kept()[0].action == notice::Action{} && undo.kept()[2].action == back);
}

// The handles of the colour picker: every colour comes back as it was given,
// and a grey or black keeps the hue of before.
void testColourPick() {
    const auto near = [](double value, double expected) { return std::abs(value - expected) < 1e-9; };
    colour::Pick pick;
    CHECK(pick.rgb() == 0x000000 && !pick.set(0x000000));
    for (const colour::Ready& ready : colour::kReady) {
        CHECK(pick.set(ready.rgb) && pick.rgb() == ready.rgb);
        CHECK(!pick.set(ready.rgb));
    }
    bool same = true;
    for (std::uint32_t rgb = 0; rgb <= 0xFFFFFF; rgb += 1237) {
        pick.set(rgb);
        same = same && pick.rgb() == rgb;
    }
    CHECK(same);

    pick.set(0x0000FF);
    CHECK(near(pick.hue(), 4.0 / 6.0) && near(pick.strength(), 1.0) && near(pick.light(), 1.0));
    pick.set(0x808080);
    CHECK(near(pick.hue(), 4.0 / 6.0) && near(pick.strength(), 0.0) && pick.pure() == 0x0000FF);
    pick.set(0x000040);
    pick.set(0x000000);
    CHECK(near(pick.strength(), 1.0) && near(pick.light(), 0.0) && pick.pure() == 0x0000FF);

    // Dragged: past an end is the end; the hue moved on a grey changes no
    // colour, and is held for the next drag of the square.
    CHECK(pick.dragSquare(2.0, 1.5) && pick.rgb() == 0x0000FF && !pick.dragSquare(1.0, 1.0));
    CHECK(pick.dragSquare(-1.0, 1.0) && pick.rgb() == 0xFFFFFF);
    CHECK(pick.dragHue(2.0 / 6.0) && pick.rgb() == 0xFFFFFF && !pick.set(0xFFFFFF));
    CHECK(pick.dragSquare(1.0, 1.0) && pick.rgb() == 0x00FF00);
    // The bar's far end is red again, and the handle stays there.
    CHECK(pick.dragHue(3.0) && pick.rgb() == 0xFF0000 && pick.hue() == 1.0 && !pick.set(0xFF0000));
}

// A value set with a slider and the field beside it (slider::Value): a drag
// goes to a step, a typed value may fall between two, one outside the range
// goes to its end, what is not a number changes nothing.
void testSliderValue() {
    using slider::Range;
    using slider::Value;

    // The hires scale: 1 to 4 by steps of 0.25.
    Value scale(Range{1.0, 4.0, 0.25}, 2.0);
    CHECK(scale.value() == 2.0 && scale.text() == "2");
    CHECK(std::abs(scale.position() - 1.0 / 3.0) < 1e-9);

    // A drag goes to the nearest step, and to the ends past them.
    CHECK(scale.drag(0.5) && scale.value() == 2.5);
    CHECK(scale.drag(0.52) == false && scale.value() == 2.5);
    CHECK(scale.drag(0.05) && scale.value() == 1.25 && scale.text() == "1.25");
    CHECK(scale.drag(-3.0) && scale.value() == 1.0);
    CHECK(scale.drag(7.0) && scale.value() == 4.0);

    // A typed value may fall between two steps; a comma is a decimal point.
    CHECK(scale.type("1.125") && scale.value() == 1.125 && scale.text() == "1.125");
    CHECK(scale.type(" 2,5 ") && scale.value() == 2.5 && scale.text() == "2.5");
    CHECK(scale.type("+3") && scale.value() == 3.0);
    // The same value typed again: a number, nothing changed.
    CHECK(scale.type("3.0") && scale.value() == 3.0 && scale.text() == "3");
    // Outside the range: its nearest end.
    CHECK(scale.type("9") && scale.value() == 4.0);
    CHECK(scale.type("-2") && scale.value() == 1.0);
    CHECK(scale.type("0") && scale.value() == 1.0);
    // Not a number: refused, the value stays.
    CHECK(scale.type("2.5"));
    for (const char* bad : {"", " ", "abc", "2.5x", "1.2.3", "1,2,3", ".", "-", "nan", "inf", "1e999", "0x10", "2 5"})
        CHECK(!scale.type(bad) && scale.value() == 2.5);
    CHECK(scale.type("1e0") && scale.value() == 1.0);

    // A value from elsewhere: into the range, on a step or not.
    CHECK(scale.set(1.3) && scale.value() == 1.3);
    CHECK(!scale.set(1.3));
    CHECK(scale.set(50.0) && scale.value() == 4.0);
    CHECK(!scale.set(std::nan("")) && scale.value() == 4.0);

    // Steps that are not binary fractions leave no noise in the value or its text.
    Value strength(Range{0.05, 1.0, 0.05}, 0.5);
    CHECK(strength.drag(0.1 / 0.95) && strength.value() == 0.15 && strength.text() == "0.15");
    CHECK(strength.drag(1.0) && strength.value() == 1.0 && strength.text() == "1");
    CHECK(strength.drag(0.0) && strength.text() == "0.05");

    // A range that is not a whole number of steps: the last step stops at the end.
    Value odd(Range{0.0, 1.0, 0.3}, 0.0);
    CHECK(odd.drag(0.99) && odd.value() == 1.0);
    CHECK(odd.drag(0.85) && odd.value() == 0.9);

    // Whole numbers (a brush of 4 to 120 pixels).
    Value brush(Range{4.0, 120.0, 1.0}, 40.0);
    CHECK(brush.type("64") && brush.text() == "64");
    CHECK(brush.type("64.5") && brush.text() == "64.5");
    CHECK(brush.drag(0.5) && brush.value() == 62.0);

    // Only whole numbers: a typed one between two is the nearest.
    Value steps(Range{1.0, 60.0, 1.0, true}, 25.0);
    CHECK(steps.type("12.5") && steps.value() == 13.0 && steps.text() == "13");
    CHECK(steps.type("0.2") && steps.value() == 1.0);

    // Under the low end, typed only: the handle stays at that end.
    Value lora(Range{0.0, 2.0, 0.05, false, 2.0}, 1.0);
    CHECK(lora.type("-0.5") && lora.value() == -0.5 && lora.position() == 0.0);
    CHECK(lora.type("-7") && lora.value() == -2.0);
    CHECK(lora.drag(-1.0) && lora.value() == 0.0);

    // A range given wrong is made sound, and the value taken into it.
    Value wrong(Range{2.0, 2.0, 0.0}, 9.0);
    CHECK(wrong.range().max > wrong.range().min && wrong.range().step > 0.0);
    CHECK(wrong.value() == wrong.range().max);
}

// The window's commands (command::kCommands) and the rule of a run
// (command::planOf): who is shown what before a command runs, and what is
// refused.
void testCommands() {
    using namespace command;

    // The table: an id is "group.name" in small letters, there once, with a title.
    for (const Spec& spec : all()) {
        const std::size_t dot = spec.id.find('.');
        CHECK(dot != std::string_view::npos && dot > 0 && dot + 1 < spec.id.size());
        CHECK(std::all_of(spec.id.begin(), spec.id.end(), [](char c) { return c == '.' || (c >= 'a' && c <= 'z'); }));
        CHECK(!spec.title.empty());
        CHECK(std::count_if(all().begin(), all().end(), [&](const Spec& other) { return other.id == spec.id; }) == 1);
        CHECK(find(spec.id) == &spec);
        // A text is typed into a field, which is a control.
        CHECK(spec.takes != Takes::Typed || spec.control);
    }
    CHECK(find("create.nothing") == nullptr && find("") == nullptr);

    const Spec& generate = *find("create.generate");
    CHECK(generate.screen == Screen::Create && generate.kind == Kind::Job);

    // Under the user's hand: it runs, and nothing is shown first.
    Plan plan = planOf(generate, Origin::User, "", false, false);
    CHECK(plan.runs() && !plan.showScreen && !plan.light && !plan.type);
    // From the search: its screen first when another is shown, no press.
    plan = planOf(generate, Origin::Palette, "", false, false);
    CHECK(plan.runs() && plan.showScreen && !plan.light);
    CHECK(!planOf(generate, Origin::Palette, "", true, false).showScreen);
    // The assistant: its screen, then its control lit.
    plan = planOf(generate, Origin::Assistant, "", false, false);
    CHECK(plan.runs() && plan.showScreen && plan.light && !plan.type);
    plan = planOf(generate, Origin::Assistant, "", true, false);
    CHECK(plan.runs() && !plan.showScreen && plan.light);

    // Not offered: refused with its reason, whoever asks.
    for (const Origin origin : {Origin::User, Origin::Palette, Origin::Assistant}) {
        plan = planOf(generate, origin, "No model yet.", true, false);
        CHECK(!plan.runs() && plan.refused == "No model yet." && !plan.light && !plan.showScreen);
    }

    // A command of the frame has no screen to show.
    const Spec& train = *find("nav.train");
    plan = planOf(train, Origin::Assistant, "", false, false);
    CHECK(plan.runs() && !plan.showScreen && plan.light);

    // A text: typed into its field, by whoever asks; never a press.
    const Spec& prompt = *find("create.prompt");
    plan = planOf(prompt, Origin::Assistant, "", false, true);
    CHECK(plan.runs() && plan.showScreen && plan.type && !plan.light);
    CHECK(planOf(prompt, Origin::Palette, "", true, true).type);
    CHECK(!planOf(prompt, Origin::Assistant, "", true, false).runs());

    // A value handed over, for a command without a control: nothing to light.
    const Spec& image = *find("create.image");
    plan = planOf(image, Origin::Assistant, "", true, true);
    CHECK(plan.runs() && !plan.light && !plan.type);
    CHECK(!planOf(image, Origin::User, "", true, false).runs());
    // A value given to a command that takes none.
    CHECK(!planOf(generate, Origin::User, "", true, true).runs());

    // One that asks first is not the assistant's to run.
    const Spec asks{"library.delete", "Delete the image", Screen::Library, Takes::Nothing, Kind::Asks};
    CHECK(!planOf(asks, Origin::Assistant, "", true, false).runs());
    CHECK(planOf(asks, Origin::User, "", true, false).runs());
    CHECK(planOf(asks, Origin::Palette, "", false, false).runs());
    // The answer about a card in use is one, either way.
    for (const char* answer : {"create.runanyway", "create.dontrun"}) {
        CHECK(!planOf(*find(answer), Origin::Assistant, "", true, false).runs());
        CHECK(planOf(*find(answer), Origin::User, "", true, false).runs() && !find(answer)->listed());
    }

    CHECK(nameOf(Origin::User) == "user" && nameOf(Origin::Assistant) == "assistant");

    // By its keys, as from the search: its screen first, no press.
    plan = planOf(generate, Origin::Shortcut, "", false, false);
    CHECK(plan.runs() && plan.showScreen && !plan.light);
    CHECK(nameOf(Origin::Shortcut) == "shortcut");

    // The shortcuts: no two commands have the same, but keys that act on their
    // own screen alone, on two screens.
    for (const Spec& spec : all())
        CHECK(spec.shortcut.empty()
              || std::count_if(all().begin(), all().end(),
                               [&](const Spec& other) {
                                   return other.shortcut == spec.shortcut
                                          && (other.everywhere || spec.everywhere || other.screen == spec.screen);
                               }) == 1);
    CHECK(find("library.delete")->shortcut == "Delete" && find("create.regionremove")->shortcut == "Delete");
    // A command of the frame has no screen of its own for its keys.
    for (const Spec& spec : all()) CHECK(spec.everywhere || spec.screen != Screen::Any);
    // In a text a key that writes, and the text's own undo, are the text's.
    for (const Spec& spec : all())
        if (!spec.shortcut.empty())
            CHECK(spec.everywhere == (spec.shortcut.starts_with("Ctrl+") && spec.shortcut != "Ctrl+Z"
                                  && spec.shortcut != "Ctrl+F" && spec.shortcut != "Ctrl+A"));
    // Keys that act in a text too write nothing there, and only on their screen.
    for (const Spec& spec : all())
        if (spec.inText) CHECK(!spec.everywhere && (spec.shortcut == "PgUp" || spec.shortcut == "PgDown"));
    CHECK(find("train.next")->inText && find("train.previous")->inText);
    CHECK(generate.shortcut == "Ctrl+Return" && shortcutLabel(generate.shortcut) == "Ctrl ↵");
    CHECK(shortcutLabel("Ctrl+K") == "Ctrl K" && shortcutLabel("") == "" && shortcutLabel("F2") == "F2");

    // The search. Nothing typed: every command it lists, in the table's
    // order; none that takes a value or only tidies the frame.
    const auto ids = [](const std::vector<const Spec*>& found) {
        std::string out;
        for (const Spec* spec : found) out += (out.empty() ? "" : " ") + std::string(spec->id);
        return out;
    };
    const std::vector<const Spec*> listed = match("");
    CHECK(!listed.empty() && listed.front()->id == "create.generate");
    for (const Spec* spec : listed) CHECK(spec->listed() && spec->takes == Takes::Nothing);
    CHECK(ids(listed).find("create.prompt") == std::string::npos);
    CHECK(ids(listed).find("activity.close") == std::string::npos);
    CHECK(ids(listed).find("frame.search") == std::string::npos);
    CHECK(ids(match("   ")) == ids(listed));
    // A title that starts with the text, whatever the letters' case.
    CHECK(ids(match("gen")) == "create.generate");
    CHECK(ids(match("GEN")) == ids(match("gen")));
    // First the title that starts with it, then a word that does, then inside.
    CHECK(ids(match("open")) == "library.tocreate train.openfolder nav.create nav.library nav.train nav.models nav.settings library.copy library.delete");
    CHECK(ids(match("lib")) == "create.inlibrary library.favourite nav.library");
    CHECK(ids(match("the")) == "create.cancel create.keepout create.sharpenrun create.putdown create.paint create.extend create.guideshown create.guideremove create.regionremove create.undostroke create.clearpaint create.recolour create.redraw create.source create.vary create.sharpen create.faces create.upscale create.copy create.delete create.favourite create.info create.inlibrary library.find library.sheet library.showsheet library.compare library.turn library.trash library.restore library.favourite library.copy library.delete train.showfolder train.add train.images train.captions train.previous train.next train.nextwithout train.fromprompt train.train train.checkpoint train.check train.start train.stop train.pick train.makesheet train.stopsheet train.use train.tryit nav.library nav.assistant activity.clear frame.undodelete library.othertools");
    CHECK(ids(match("show")) == "create.keepout create.tune create.source create.inlibrary library.favourites library.othertools library.showall library.showsheet library.trash train.showfolder train.images nav.assistant frame.activity create.guideshown");
    CHECK(ids(match("a")).starts_with("train.add create.paint create.regions create.regionsclear create.clearpaint create.recolour create.info library.showall library.selectall library.sheet library.close models.import train.openfolder train.nextwithout train.check train.pick nav.assistant frame.activity"));
    // Each word typed must be there, in any order.
    CHECK(ids(match("activity show")) == "frame.activity");
    CHECK(ids(match("open  train ")) == "nav.train");
    CHECK(match("zebra").empty() && match("open zebra").empty());
}

// What Create holds for a run (create::RunChoices): the size kept by its name
// across the families, the steps and the guidance kept for each model.
void testRunChoices() {
    using imagesize::Size;
    const auto model = [](const char* id, ModelType type, bool anySize = true) {
        models::Entry m;
        m.id   = id;
        m.type = type;
        m.capabilities.hiresCapable = anySize;
        m.capabilities.pixelHiresCapable = anySize;
        return m;
    };
    const models::Entry sd = model("sd", ModelType::SD15), xl = model("xl", ModelType::SDXL),
                        fixed = model("fixed", ModelType::SDXL, false);
    AppConfig settings;
    settings.modelConfigs["xl"].numSteps      = 6;
    settings.modelConfigs["xl"].guidanceScale = 2.0f;

    create::RunChoices choices;
    choices.setModel(nullptr, settings);
    CHECK((choices.size() == Size{512, 512}));

    // A model starts at its family's own size and at its settings.
    choices.setModel(&xl, settings);
    CHECK((choices.run() == create::Run{{1024, 1024}, 6, 2.0f}));
    CHECK(choices.sizeIndex() == 0 && choices.sizeFixed().empty());

    // A size by its name, kept by it in the other family.
    CHECK(choices.setSize("Portrait") && choices.size() == (Size{832, 1216}) && choices.sizeIndex() == 1);
    CHECK(!choices.setSize("portrait") && !choices.setSize("") && choices.sizeIndex() == 1);
    choices.setModel(&sd, settings);
    CHECK((choices.run() == create::Run{{512, 768}, settings.defaultNumSteps, settings.defaultGuidanceScale}));

    // What is changed is that model's, and comes back with it.
    choices.setSteps(40);
    choices.setGuidance(5.5);
    choices.setModel(&xl, settings);
    CHECK(choices.steps() == 6 && choices.guidance() == 2.0f);
    choices.setModel(&sd, settings);
    CHECK(choices.steps() == 40 && choices.guidance() == 5.5f);

    // One changed, the other goes on following the settings.
    choices.setModel(&xl, settings);
    choices.setSteps(8);
    settings.modelConfigs["xl"].guidanceScale = 3.0f;
    choices.setModel(&xl, settings);
    CHECK(choices.steps() == 8 && choices.guidance() == 3.0f);

    // Within the sliders; what is not a number changes nothing.
    choices.setSteps(0);
    CHECK(choices.steps() == 1);
    choices.setSteps(900);
    choices.setSteps(std::nan(""));
    CHECK(choices.steps() == 60);
    choices.setGuidance(99);
    CHECK(choices.guidance() == 15.0f);

    // A model set further than the sliders' ends keeps its value.
    settings.modelConfigs["far"].numSteps      = 100;
    settings.modelConfigs["far"].guidanceScale = 0.5f;
    const models::Entry far = model("far", ModelType::SD15);
    choices.setModel(&far, settings);
    CHECK(choices.steps() == 100 && choices.stepsRange().max == 100.0);
    CHECK(choices.guidance() == 0.5f && choices.guidanceRange().min == 0.5);

    // A model with one size: its own, and the one chosen before comes back.
    choices.setModel(&xl, settings);
    CHECK(choices.setSize("Wide"));
    choices.setModel(&fixed, settings);
    CHECK((choices.size() == Size{1024, 1024}) && !choices.sizeFixed().empty() && !choices.setSize("Tall"));
    choices.setModel(&xl, settings);
    CHECK((choices.size() == Size{1344, 768}));

    // The count and the sheet, the same for every model; one image has none.
    CHECK(choices.images() == 1 && !choices.run().sheet);
    choices.setSheet(true);
    CHECK(choices.sheetTicked() && !choices.run().sheet);
    CHECK(choices.setImages(100) && choices.images() == 64 && !choices.setImages(0) && !choices.setImages(-3));
    CHECK(choices.images() == 64 && choices.setImages(4));
    CHECK(choices.run().images == 4 && choices.run().sheet);
    choices.setModel(&sd, settings);
    CHECK(choices.run().images == 4 && choices.run().sheet);

    // A locked seed: for one image; the count comes back after.
    choices.lockSeed(77);
    CHECK(choices.seedLocked() && choices.seedText() == "77" && choices.run().seed == 77 && choices.run().images == 1 && !choices.run().sheet);
    CHECK(!choices.imagesFixed().empty() && !choices.setImages(2));
    choices.lockSeed(std::nullopt);
    CHECK(!choices.run().seed && choices.run().images == 4 && choices.run().sheet && choices.imagesFixed().empty());

    // Typed: a whole number from 0, under what a run's sums need; nothing else
    // changes it, and an empty text lets it go.
    CHECK(choices.setSeed(" 42 ") && choices.run().seed == 42);
    for (const char* bad : {"-1", "4.5", "12a", "x", "4611686018427387904", "99999999999999999999"})
        CHECK(!choices.setSeed(bad) && choices.run().seed == 42);
    CHECK(choices.setSeed("4611686018427387903") && choices.seedText() == "4611686018427387903");
    CHECK(choices.setSeed("0") && choices.run().seed == 0);
    CHECK(choices.setSeed(" ") && !choices.seedLocked() && choices.seedText().empty());

    // Sharpened during the run: not at first, a model's own, none on one size.
    CHECK(!choices.run().sharpen && choices.setSharpens(true) && choices.run().sharpen);
    choices.setModel(&xl, settings);
    CHECK(!choices.sharpens());
    choices.setModel(&fixed, settings);
    CHECK(!choices.setSharpens(true) && !choices.sharpens());
    choices.setModel(&sd, settings);
    CHECK(choices.sharpens() && choices.setSharpens(false) && !choices.run().sharpen);

    // An image to redraw: its size as the model runs it, no choice of one, no
    // pass that sharpens; what was chosen comes back after.
    CHECK(choices.setSize("Portrait") && choices.setSharpens(true));
    choices.setSource(Size{640, 512});
    CHECK((choices.run().size == Size{640, 512}) && choices.sizeIndex() == -1 && !choices.sizeFixed().empty());
    CHECK(!choices.setSize("Square") && !choices.run().sharpen && !choices.setSharpens(false));
    choices.setSource(Size{3000, 2000});
    CHECK(choices.size() == imagesize::forSource(3000, 2000, ModelType::SD15));
    // With sides to extend: the canvas, as the model takes it.
    choices.setSource(Size{512, 512}, {.left = 256, .top = 64});
    CHECK((choices.run().size == Size{768, 576}) && !choices.setSize("Square"));
    choices.setSource(Size{512, 512}, {.left = 512, .right = 512});
    CHECK((choices.size() == Size{1024, 512}));
    choices.setModel(&fixed, settings);
    CHECK((choices.size() == Size{1024, 1024}));
    choices.setModel(&sd, settings);
    choices.setSource(std::nullopt);
    CHECK((choices.size() == Size{512, 768}) && choices.sizeFixed().empty() && choices.run().sharpen);

    // An image opened: its values, also past the sliders; what has no control
    // is given until it is crossed.
    create::Opened image;
    image.steps    = 90;
    image.guidance = 0.5f;
    image.seed     = 5;
    image.given.size     = Size{640, 448};
    image.given.sampling = create::Sampling{Sampler::Euler, NoiseSchedule::Normal};
    image.given.rescale  = 0.7f;
    HiresConfig pass;
    pass.enabled = true;
    pass.scale   = 1.25f;
    image.given.pass = pass;
    choices.open(image);
    CHECK((choices.size() == Size{640, 448}) && choices.sizeIndex() == -1 && choices.run().seed == 5);
    CHECK(choices.steps() == 90 && choices.stepsRange().max == 90.0 && choices.guidanceRange().min == 0.5);
    CHECK(!choices.sharpens() && choices.run().given.pass && !choices.run().given.size);
    const auto givenIds = [&choices] {
        std::string ids;
        for (const auto& item : choices.given().items()) ids += item.id + " ";
        return ids;
    };
    CHECK(givenIds() == "size sampler rescale pass ");
    // Not with an image to redraw; a named size and the tick take their place.
    choices.setSource(Size{512, 512});
    CHECK(givenIds() == "sampler rescale " && !choices.run().given.pass);
    choices.setSource(std::nullopt);
    choices.setModel(&xl, settings);
    CHECK((choices.size() == Size{1280, 896}));
    choices.setModel(&sd, settings);
    CHECK((choices.size() == Size{640, 448}));
    CHECK(choices.setSize("Portrait") && choices.setSharpens(true) && givenIds() == "sampler rescale ");
    CHECK(choices.dropGiven("sampler") && !choices.dropGiven("sampler") && !choices.dropGiven("x"));
    CHECK(choices.dropGiven("rescale") && choices.run().given == create::Given{});

    // What is shown once a run is over.
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / "domain_tests_shown_after";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string base = (dir / "img_7.png").string();
    create::Run one, three;
    three.images = 3;
    three.sheet  = true;
    CHECK(create::shownAfter(base, one).empty() && create::shownAfter(base, three).empty());
    const auto touch = [](const std::string& path) { std::ofstream(path) << "x"; };
    touch(base);
    CHECK(create::shownAfter(base, one) == base);
    touch(gallery::batchImagePath(base, 1, 3));
    touch(gallery::batchImagePath(base, 2, 3));
    CHECK(create::shownAfter(base, three) == gallery::batchImagePath(base, 2, 3));   // stopped in the third
    touch(sheet::batchSheetPath(base));
    CHECK(create::shownAfter(base, three) == sheet::batchSheetPath(base));
    three.sheet = false;
    CHECK(create::shownAfter(base, three) == gallery::batchImagePath(base, 2, 3));
    fs::remove_all(dir);
}

// An image opened in Create (create::openedOf): what it gives a run.
void testOpenedImage() {
    models::Entry sd;
    sd.id = "sd";
    sd.capabilities.hiresCapable = sd.capabilities.pixelHiresCapable = true;
    gallery::GenerationRecord r;
    r.modelId = "sd"; r.compiledPrompt = "a cat";
    r.steps = 20; r.cfg = 7.0f; r.seed = 9; r.width = 512; r.height = 768;
    const auto opened = [&](const std::string& now = "a cat", const std::vector<upscale::UpscalerInfo>& upscalers = {}) {
        return create::openedOf(r, gallery::planReuse(r, {{"sd", true}}, 0, {}), sd, now, upscalers, 12282);
    };
    // A plain one: all of it has a control.
    create::Opened o = opened();
    CHECK((o.size == imagesize::Size{512, 768}) && o.steps == 20 && o.guidance == 7.0f && o.seed == 9);
    CHECK(o.given == create::Given{} && o.notes.empty() && !o.sharpens);
    CHECK(opened("a cat, masterpiece").notes.size() == 1);

    r.width = 640; r.sampler = "euler"; r.schedule = "normal"; r.negativeCfg = 7.0f; r.cfgRescale = 0.7f;
    o = opened();
    CHECK(!o.size && (o.given.size == imagesize::Size{640, 768}) && o.given.sampling && o.given.negativeGuidance == 0.0f);
    CHECK(o.given.items().size() == 3 && o.given.items()[0].text == "Size 640 \xc3\x97 768");

    // The pass of the tick is the tick; another is given; one given to the
    // finished image is none of the run's.
    r = {}; r.modelId = "sd"; r.compiledPrompt = "a cat"; r.width = r.height = 512;
    const HiresConfig own = sharpen::duringRun({512, 512}, ModelType::SD15, 12282);
    CHECK(own.enabled);
    r.hires.enabled = true; r.hires.mode = "latent"; r.hires.scale = own.scale; r.hires.strength = own.strength;
    CHECK(opened().sharpens && !opened().given.pass);
    r.hires.strength = 0.3f;
    CHECK(!opened().sharpens && opened().given.pass && opened().given.pass->strength == 0.3f);
    r.hires.source = "img_1.png";
    const std::vector<gallery::ReuseModel> there = {{"sd", true}};
    const gallery::ReusePlan               after = gallery::planReuse(r, there, 0, {});
    CHECK(!opened().given.pass && after.notes.size() == 1);
    // With an upscaler: the image's own, or none and it is said.
    r.hires.source.clear(); r.hires.mode = "upscaler"; r.hires.upscaler = "u2";
    CHECK(!opened().given.pass && opened().notes.size() == 1);
    upscale::UpscalerInfo one, two;
    one.id = "u1"; two.id = "u2";
    CHECK(opened("a cat", {one, two}).given.pass && opened("a cat", {one, two}).given.pass->upscaler.id == "u2");
}

// How far a run is and its time left (jobs::RunProgress), on a made-up clock.
void testRunProgress() {
    using jobs::RunProgress;
    using Stage = GenerationStage;
    const auto at = [](double seconds) {
        return RunProgress::Clock::time_point(
            std::chrono::duration_cast<RunProgress::Clock::duration>(std::chrono::duration<double>(seconds)));
    };
    const auto near = [](std::optional<double> value, double expected) {
        return value && std::abs(*value - expected) < 0.01;
    };

    RunProgress run;
    run.begin(2, 10);
    run.report(1, 0, Stage::LoadingModel, at(0));
    CHECK(run.share() == -1.0 && !run.secondsLeft());
    // The first step is slow, and is not gone by.
    run.report(1, 0, Stage::Denoising, at(5));
    run.report(1, 1, Stage::Denoising, at(9));
    run.report(1, 2, Stage::Denoising, at(10));
    CHECK(!run.secondsLeft() && std::abs(run.share() - 0.1) < 1e-9);
    run.report(1, 3, Stage::Denoising, at(11));
    CHECK(near(run.secondsLeft(), 17.0));   // 7 of this one, 10 of the next
    // Steps missed between two reports.
    run.report(1, 10, Stage::Denoising, at(18));
    CHECK(near(run.secondsLeft(), 10.0));
    // The decode of one that is not the last keeps its share; time goes on.
    run.report(1, 10, Stage::DecodingImage, at(20));
    CHECK(std::abs(run.share() - 0.5) < 1e-9 && near(run.secondsLeft(), 8.0));
    // The next image, said before its step is back at 0: not the twentieth.
    run.report(2, 10, Stage::DecodingImage, at(21));
    CHECK(run.image() == 2 && run.step() == 0 && std::abs(run.share() - 0.5) < 1e-9);
    run.report(2, 0, Stage::Denoising, at(21));
    CHECK(std::abs(run.share() - 0.5) < 1e-9 && near(run.secondsLeft(), 13.0));   // 10 steps, an end of 3 s
    run.report(2, 1, Stage::Denoising, at(22));
    run.report(2, 10, Stage::Denoising, at(31));
    CHECK(near(run.secondsLeft(), 3.0));
    // The last decode counts no step, and one longer than expected says nothing.
    run.report(2, 10, Stage::DecodingImage, at(32));
    CHECK(run.share() == -1.0 && near(run.secondsLeft(), 2.0));
    run.report(2, 10, Stage::DecodingImage, at(40));
    CHECK(!run.secondsLeft());

    // A new run knows nothing of the one before; one step is never timed.
    run.begin(1, 1);
    CHECK(run.image() == 1 && run.step() == 0 && !run.secondsLeft());
    run.report(1, 1, Stage::Denoising, at(50));
    CHECK(run.share() == 1.0 && !run.secondsLeft());

    CHECK(jobs::shortDuration(0.2) == "1 s" && jobs::shortDuration(7.1) == "8 s" && jobs::shortDuration(59) == "59 s");
    CHECK(jobs::shortDuration(59.5) == "1 min" && jobs::shortDuration(61) == "2 min");
    CHECK(jobs::shortDuration(3600) == "1 h" && jobs::shortDuration(3900) == "1 h 5 min");

    // What there is to count, found on the way: the tiles of an upscale.
    RunProgress tiles;
    tiles.begin(1, 0);
    tiles.expect(1, 0);
    tiles.report(1, 0, Stage::Upscaling, at(0));
    CHECK(tiles.share() == -1.0);
    tiles.expect(1, 4);
    tiles.report(1, 1, Stage::Upscaling, at(1));
    CHECK(std::abs(tiles.share() - 0.25) < 1e-9);
    // A sharpen: the tiles of its upscaler, then its steps, at their own pace.
    RunProgress sharpened;
    sharpened.begin(1, 0);
    sharpened.expect(1, 4);
    for (int tile = 1; tile <= 4; ++tile) sharpened.report(1, tile, Stage::Upscaling, at(tile));
    sharpened.expect(1, 10);
    sharpened.report(1, 0, Stage::LoadingModel, at(5));
    CHECK(sharpened.share() == -1.0 && !sharpened.secondsLeft() && sharpened.step() == 0);
    sharpened.report(1, 1, Stage::HiresDenoising, at(20));
    sharpened.report(1, 3, Stage::HiresDenoising, at(40));
    CHECK(std::abs(sharpened.share() - 0.3) < 1e-9 && near(sharpened.secondsLeft(), 70.0));
    // The faces: none yet, then two of three steps each.
    RunProgress faces;
    faces.begin(1, 0);
    faces.expect(0, 0);
    faces.report(0, 0, Stage::DetectingFaces, at(0));
    CHECK(faces.share() == -1.0 && faces.images() == 1);
    faces.expect(2, 3);
    faces.report(1, 3, Stage::Denoising, at(4));
    faces.report(2, 0, Stage::Denoising, at(5));
    CHECK(faces.images() == 2 && std::abs(faces.share() - 0.5) < 1e-9);
}

// The strip of Create and the image it shows (create::ImageStrip).
void testImageStrip() {
    using Files = std::vector<std::string>;
    create::ImageStrip strip;
    CHECK(strip.files().empty() && strip.shown().empty() && strip.shownIndex() == -1 && !strip.watch());

    // A run followed to its end: what it leaves is shown.
    strip.runStarted();
    CHECK(strip.running() && strip.watching());
    CHECK(strip.wrote("a") && strip.wrote("b") && !strip.wrote("a") && !strip.wrote(""));
    CHECK(strip.shown().empty());
    strip.runEnded("b");
    CHECK((strip.files() == Files{"b", "a"}) && strip.shown() == "b" && !strip.running() && !strip.watching());

    // Another image looked at meanwhile keeps the view; coming back too.
    strip.runStarted();
    CHECK(strip.pick("a") && !strip.pick("zebra") && strip.running() && !strip.watching());
    strip.wrote("c");
    strip.runEnded("c");
    CHECK(strip.shown() == "a" && strip.shownIndex() == 2);
    strip.runStarted();
    strip.pick("b");
    CHECK(strip.watch() && strip.watching());
    strip.runEnded("");   // cancelled before its first image
    CHECK(strip.shown() == "b" && strip.files().size() == 3);

    // The next of the line takes the view from the run before it only.
    {
        create::ImageStrip line;
        line.runStarted();
        line.wrote("1");
        line.runEnded("1");
        line.nextStarted();
        CHECK(line.watching() && line.shown() == "1");
        line.pick("1");
        line.runEnded("2");
        line.nextStarted();
        CHECK(line.running() && !line.watching() && line.shown() == "1");
        CHECK(line.watch());
        line.runEnded("");
        line.nextStarted();
        CHECK(line.watching());
    }

    // A run made from an image shows it, at its start and on the way back.
    {
        create::ImageStrip of;
        of.wrote("1");
        of.wrote("2");
        of.runStarted("1");
        CHECK(of.watching() && of.shown() == "1" && of.source() == "1");
        of.pick("2");
        CHECK(of.shown() == "2" && of.watch() && of.shown() == "1");
        of.runEnded("");   // nothing was made of it
        CHECK(of.shown() == "1" && of.source().empty());
        of.nextStarted("2");
        CHECK(of.shown() == "2");
        of.pick("1");
        of.runEnded("3");
        of.nextStarted("2");
        CHECK(of.shown() == "1" && of.source() == "2");
        // Its source deleted meanwhile is not shown any more.
        of.removed("2");
        CHECK(of.source().empty() && of.watch() && of.shown() == "1");
    }

    // Deleted: the one after it, at the end the one before; then back.
    strip.removed("b");
    CHECK((strip.files() == Files{"c", "a"}) && strip.shown() == "a");
    strip.removed("a");
    CHECK(strip.shown() == "c" && (strip.gone() == Files{"b", "a"}));
    strip.removed("c");
    CHECK(strip.shown().empty() && strip.files().empty());
    strip.restored("c");
    strip.restored("a");
    strip.restored("b");
    CHECK((strip.files() == Files{"c", "b", "a"}) && strip.shown() == "b" && strip.gone().empty());

    // Several at once are one deletion, brought back the last one first.
    {
        create::ImageStrip some;
        for (const char* file : {"1", "2", "3", "4"}) some.wrote(file);
        some.pick("3");
        some.removed("1");
        some.removed(Files{"3", "2", "elsewhere"});
        CHECK((some.files() == Files{"4"}) && some.shown() == "4");
        CHECK((some.goneLast() == Files{"3", "2", "elsewhere"}) && some.gone().size() == 4);
        some.restored("elsewhere");
        some.restored("2");
        some.restored("3");
        CHECK((some.files() == Files{"4", "3", "2"}) && some.shown() == "3" && (some.goneLast() == Files{"1"}));
        // One that cannot come back leaves Undo to the one before.
        some.removed("2");
        some.forget("2");
        CHECK((some.goneLast() == Files{"1"}) && (some.files() == Files{"4", "3"}));
        some.forget("1");
        CHECK(some.goneLast().empty());
    }

    // One that is not shown leaves the view alone.
    strip.removed("a");
    CHECK(strip.shown() == "b");

    // A dropped image is shown and does not join; deleted, the newest is.
    strip.showOther("drop");
    CHECK(strip.shown() == "drop" && strip.shownIndex() == -1 && strip.files().size() == 2);
    strip.removed("drop");
    CHECK(strip.shown() == "c");
    strip.restored("drop");
    CHECK(strip.shown() == "drop" && strip.files().size() == 2 && (strip.gone() == Files{"a"}));

    // Deleted in the Library: back, it does not take the view of Create.
    strip.removed("elsewhere");
    strip.removed("b");
    CHECK(strip.shown() == "drop" && strip.files() == Files{"c"});
    strip.restored("b");
    strip.restored("elsewhere");
    CHECK(strip.shown() == "drop" && (strip.files() == Files{"c", "b"}) && (strip.gone() == Files{"a"}));
}

// The requests behind the run that goes on (jobs::WaitingLine).
void testWaitingLine() {
    jobs::WaitingLine line;
    CHECK(line.empty() && !line.next() && !line.remove(1) && line.clear().empty());
    const auto ask = [&line](const char* title) {
        jobs::Waiting request;
        request.command = "create.generate";
        request.title   = title;
        return line.add(std::move(request));
    };
    const int  a = ask("a");
    const int  b = ask("b");
    const int  c = ask("c");
    CHECK(a != b && b != c && line.entries().size() == 3 && line.entries().front().title == "a");

    // One of the middle goes; the order stays.
    const auto gone = line.remove(b);
    CHECK(gone && gone->title == "b" && gone->command == "create.generate" && !line.remove(b));
    const auto first = line.next();
    CHECK(first && first->id == a && !line.remove(a));
    // One asked later is behind, and has a number of its own.
    const int d = ask("d");
    CHECK(d > c && line.next()->id == c && line.next()->id == d && line.empty());
    ask("e");
    ask("f");
    CHECK(line.clear().size() == 2 && line.empty() && ask("g") > d);

    // Each kind: what it writes, what it is made from, what it is called.
    {
        GenerationJob generation;
        generation.outputPath = "/out/g.png";
        const jobs::AnyJob made = generation;
        CHECK(jobs::outputOf(made) == "/out/g.png" && jobs::sourceOf(made).empty());
        CHECK(jobs::doingOf(made) == "Generating" && jobs::failedTitleOf(made) == "Generation failed");
        generation.params.initImagePath = "/out/a.png";
        const jobs::AnyJob redrawn = generation;
        CHECK(jobs::sourceOf(redrawn) == "/out/a.png" && jobs::doingOf(redrawn) == "Redrawing");
        CHECK(jobs::failedTitleOf(redrawn) == "Redraw failed");
        generation.params.extend.left = 64;
        const jobs::AnyJob extended = generation;
        CHECK(jobs::doingOf(extended) == "Extending" && jobs::failedTitleOf(extended) == "Not extended");
        UpscaleJob bigger;
        bigger.sourcePath = "/out/a.png";
        bigger.outputPath = "/out/b.png";
        bigger.scale      = 2;
        const jobs::AnyJob upscaled = bigger;
        CHECK(jobs::outputOf(upscaled) == "/out/b.png" && jobs::sourceOf(upscaled) == "/out/a.png");
        CHECK(jobs::doingOf(upscaled) == "Upscale ×2" && jobs::failedTitleOf(upscaled) == "Upscale failed");
        DetailJob faces;
        faces.request.sourcePath = "/out/a.png";
        faces.request.outputPath = "/out/c.png";
        const jobs::AnyJob fixed = faces;
        CHECK(jobs::outputOf(fixed) == "/out/c.png" && jobs::sourceOf(fixed) == "/out/a.png");
        SharpenJob sharper;
        sharper.request.sourcePath = "/out/a.png";
        sharper.request.outputPath = "/out/d.png";
        const jobs::AnyJob sharpened = sharper;
        CHECK(jobs::outputOf(sharpened) == "/out/d.png" && jobs::sourceOf(sharpened) == "/out/a.png");
        CHECK(jobs::doingOf(sharpened) == "Sharpen detail" && jobs::failedTitleOf(sharpened) == "Not sharpened");
        recolour::Request area;
        area.sourcePath = "/out/a.png";
        area.outputPath = "/out/e.png";
        const jobs::AnyJob recoloured = area;
        CHECK(jobs::outputOf(recoloured) == "/out/e.png" && jobs::sourceOf(recoloured) == "/out/a.png");
        const jobs::AnyJob sheet = SheetJob{{"/out/a.png", "/out/b.png"}, "/out/sheet_1.png"};
        CHECK(jobs::outputOf(sheet) == "/out/sheet_1.png" && jobs::sourceOf(sheet).empty());
        CHECK(jobs::doingOf(sheet) == "Sheet" && jobs::failedTitleOf(sheet) == "Sheet not made");
        CHECK(jobs::doingOf(recoloured) == "Recolour" && jobs::failedTitleOf(recoloured) == "Not recoloured");
        CHECK(jobs::doingOf(fixed) == "Fix faces" && jobs::failedTitleOf(fixed) == "Faces not fixed");
    }

    // How many times an upscale enlarges.
    {
        upscale::UpscalerInfo four;
        upscale::UpscalerInfo two;
        upscale::UpscalerInfo same;
        two.scale  = 2;
        same.scale = 1;
        upscale::Factor factor;
        CHECK(factor.of(four) == 2 && (upscale::Factor::offered(four) == std::vector<int>{2, 4}));
        CHECK(factor.set(4, four) && factor.of(four) == 4 && !factor.set(3, four));
        CHECK(factor.of(two) == 2 && !factor.set(4, two) && factor.of(four) == 4);
        CHECK((upscale::Factor::offered(same) == std::vector<int>{1}) && factor.of(same) == 1);
    }

    // What Activity says of one.
    jobbuilder::Request request;
    CHECK(jobs::waitingTitle(request) == "No prompt");
    request.givenPrompt = "masterpiece, a fox";
    CHECK(jobs::waitingTitle(request) == "masterpiece, a fox");
    request.typedPrompt = PromptParser::parse("a fox, in a forest", "text");
    CHECK(jobs::waitingTitle(request) == "a fox, in a forest");
    GenerationParams params;
    params.width = params.height = 0;
    params.numImages             = 1;
    CHECK(jobs::waitingNote("XL", params) == "XL");
    params.width     = 832;
    params.height    = 1216;
    params.numImages = 3;
    CHECK(jobs::waitingNote("XL", params) == "XL · 832 x 1216 · 3 images");
    params.width = params.height = 0;
    params.initImagePath         = "/out/a.png";
    CHECK(jobs::waitingNote("XL", params) == "XL · from a.png · 3 images");
}

// Vary: the request from an image's data (vary::requestFromRecord).
void testVaryRequest() {
    models::Entry model;
    model.id          = "xl";
    model.displayName = "XL";
    model.path        = "/models/xl";
    model.type        = ModelType::SDXL;
    model.capabilities.hiresCapable   = true;
    model.capabilities.loraCompatible = true;
    const std::vector<models::Entry> installed{model};
    const std::vector<std::string>   loras{"/loras/other.safetensors", "/loras/style.safetensors"};

    gallery::GenerationRecord record;
    record.modelId          = "xl";
    record.modelName        = "XL";
    record.modelType        = "sdxl";
    record.prompt           = PromptParser::parse("a fox", "text");
    record.compiledPrompt   = "masterpiece, a fox";
    record.compiledNegative = "text";
    record.seed             = 5;
    record.steps            = 12;
    record.cfg              = 4.5f;
    record.sampler          = "euler_a";
    record.width            = 832;
    record.height           = 1216;
    record.loras            = {{"style.safetensors", 0.8f}};

    const auto asked = [&](const gallery::GenerationRecord& r) {
        return vary::requestFromRecord(&r, installed, loras, 99, "/out/new.png");
    };
    const vary::FromRecord made = asked(record);
    CHECK(made.whyNot.empty());
    const jobbuilder::Built built = jobbuilder::build(made.request);
    CHECK(built.changed.empty() && built.seed.value == 99 && built.job.params.seed == 99);
    CHECK(built.job.prompt == "masterpiece, a fox" && built.job.negativePrompt == "text");
    CHECK(built.job.modelDir == "/models/xl" && built.job.outputPath == "/out/new.png");
    CHECK(built.job.params.numSteps == 12 && built.job.params.guidanceScale == 4.5f);
    CHECK(built.job.params.width == 832 && built.job.params.height == 1216 && built.job.params.numImages == 1);
    CHECK(built.job.params.sampler == sd::samplerFromId("euler_a"));
    CHECK(built.job.params.loras.size() == 1 && built.job.params.loras.front().path == "/loras/style.safetensors"
          && built.job.params.loras.front().scale == 0.8f);
    CHECK(built.job.params.source && built.job.params.source->modelId == "xl"
          && built.job.params.source->prompt == record.prompt);

    // Why not, each in its words.
    CHECK(!vary::requestFromRecord(nullptr, installed, loras, 1, "").whyNot.empty());
    auto r = record;
    r.otherTool.enabled = true;
    CHECK(asked(r).whyNot == "This image has no settings of the app.");
    r = record;
    r.modelId = "gone";
    CHECK(asked(r).whyNot == "Its model is not installed: XL.");
    r = record;
    r.loras.push_back({"lost.safetensors", 1.0f});
    CHECK(asked(r).whyNot == "Its LoRA is not in the folder: lost.safetensors.");
    r = record;
    r.img2img.enabled = true;
    CHECK(asked(r).whyNot == "It was made from another image.");
    r = record;
    r.control.enabled = true;
    CHECK(asked(r).whyNot == "It was made with a guide image.");
    // A second pass is run again as it was, but for an upscaler's.
    r = record;
    r.hires.enabled = true;
    r.hires.mode    = "latent";
    r.hires.scale   = 1.25f;
    CHECK(asked(r).whyNot.empty() && asked(r).request.panel.hires.enabled);
    r.hires.mode = "upscaler";
    CHECK(asked(r).whyNot.empty() && !asked(r).request.panel.hires.enabled);
    // One sharpened once it was made gives a plain image.
    r.hires.mode   = "pixel";
    r.hires.source = "fox.png";
    CHECK(asked(r).whyNot.empty() && !asked(r).request.panel.hires.enabled);
}

// Sharpen detail: the size the app chooses, the request from an image's data,
// why it is not offered, and the pass of "Sharpen during the run".
void testSharpenRequest() {
    using imagesize::sharpenPass;
    using imagesize::Size;
    constexpr long long card12 = 12282, card16 = 16376;
    const ModelType     sd = ModelType::SD15, xl = ModelType::SDXL;
    const auto          sizeOf = [](Size base, ModelType family, long long card) {
        const auto pass = sharpenPass(base, family, card);
        return pass ? pass->size : Size{};
    };
    CHECK((sizeOf({512, 512}, sd, card12) == Size{768, 768}) && (sizeOf({1024, 1024}, xl, card12) == Size{1152, 1152}));
    CHECK((sizeOf({1024, 1024}, xl, card16) == Size{1536, 1536}) && (sizeOf({1024, 1024}, xl, 0) == Size{1536, 1536}));
    CHECK((sizeOf({512, 768}, sd, card12) == Size{576, 896}) && (sizeOf({512, 768}, sd, card16) == Size{768, 1152}));
    CHECK((sizeOf({832, 1216}, xl, card12) == Size{896, 1344}));
    // Larger than the card runs already; no size at all.
    CHECK(!sharpenPass({1536, 1024}, xl, card12) && !sharpenPass({}, xl, card12));
    // Every size of the panel has one on every card: larger, within what runs
    // well, all but whole, and the scale gives it again.
    for (const ModelType family : {sd, xl})
        for (const imagesize::NamedSize& named : imagesize::named(family))
            for (const long long card : {card12, card16, 0LL}) {
                const auto pass = sharpenPass(named.size, family, card);
                CHECK(pass.has_value());
                if (!pass) continue;
                CHECK(pass->size.w > named.size.w && pass->size.h > named.size.h);
                CHECK(!imagesize::hiresPassSlow(pass->size, family, card));
                CHECK(imagesize::hiresPassSize(named.size, pass->scale, family) == pass->size);
                const imagesize::Cover cover = imagesize::coverOf(named.size, pass->size);
                CHECK(static_cast<double>(pass->size.pixels()) >= 0.96 * static_cast<double>(cover.scaled.pixels()));
            }

    models::Entry model;
    model.id   = "xl";
    model.path = "/models/xl";
    model.type = xl;
    model.capabilities.hiresCapable      = true;
    model.capabilities.pixelHiresCapable = true;
    sharpen::Installed installed;
    installed.models = {model};
    installed.loras  = {"/loras/other.safetensors", "/loras/style.safetensors"};
    installed.cardMb = card12;

    gallery::GenerationRecord record;
    record.modelId          = "xl";
    record.modelName        = "XL";
    record.compiledPrompt   = "masterpiece, a fox";
    record.compiledNegative = "text";
    record.seed             = 5;
    record.steps            = 12;
    record.cfg              = 4.5f;
    record.width            = 832;
    record.height           = 1216;
    record.loras            = {{"style.safetensors", 0.8f}};
    const auto asked = [&](const gallery::GenerationRecord& r) {
        return sharpen::requestFromRecord(&r, installed, "/out/a.png", "/out/b.png");
    };
    {
        const sharpen::FromRecord made = asked(record);
        const GenerationParams&   p    = made.request.params;
        CHECK(made.whyNot.empty() && (made.size == Size{896, 1344}));
        CHECK(made.request.sourcePath == "/out/a.png" && made.request.outputPath == "/out/b.png");
        CHECK(made.request.modelDir == "/models/xl" && made.request.prompt == "masterpiece, a fox"
              && made.request.negativePrompt == "text");
        CHECK(p.seed == 5 && p.numSteps == 12 && p.guidanceScale == 4.5f && p.width == 832 && p.height == 1216);
        CHECK(p.hires.enabled && p.hires.mode == UpscaleMode::Pixel && p.hires.strength == 0.5f && p.hires.steps == 0);
        CHECK(p.hiresExtraSteps() == 6);
        CHECK(p.loras.size() == 1 && p.loras.front().path == "/loras/style.safetensors");
        // The upscaler when there is one.
        upscale::UpscalerInfo four;
        four.id = "x4";
        installed.upscaler = four;
        CHECK(asked(record).request.params.hires.mode == UpscaleMode::Upscaler
              && asked(record).request.params.hires.upscaler.id == "x4");
        installed.upscaler.reset();
    }
    // One made from another image, whole or extended, starts from itself.
    auto r = record;
    r.img2img.enabled = true;
    r.control.enabled = true;
    CHECK(asked(r).whyNot.empty() && asked(r).request.params.initImagePath.empty()
          && !asked(r).request.params.control.enabled());
    r.img2img.inpaint = true;
    CHECK(asked(r).whyNot == "Only a part of it was redrawn.");
    r.img2img.extend.left = 128;
    CHECK(asked(r).whyNot.empty() && asked(r).request.params.width == 832 && !asked(r).request.params.extend.any());

    // Why not, each in its words.
    CHECK(sharpen::requestFromRecord(nullptr, installed).whyNot == "This image has no settings of the app.");
    r = record;
    r.hires.enabled = true;
    CHECK(asked(r).whyNot == "Already sharpened.");
    r = record;
    r.upscale.enabled = true;
    CHECK(asked(r).whyNot == "It was upscaled: sharpen the image it was made from.");
    r = record;
    r.modelId = "gone";
    CHECK(asked(r).whyNot == "Its model is not installed: XL.");
    r = record;
    r.loras.push_back({"lost.safetensors", 1.0f});
    CHECK(asked(r).whyNot == "Its LoRA is not in the folder: lost.safetensors.");
    r = record;
    r.width  = 1536;
    r.height = 1024;
    CHECK(asked(r).whyNot == "It is already as large as this graphics card can sharpen.");
    installed.models.front().capabilities.pixelHiresCapable = false;
    CHECK(asked(record).whyNot == "Its model has one size.");
    installed.models.front().capabilities.vaeEncoderAvailable = false;
    CHECK(asked(record).whyNot == "Its model has no VAE encoder: it cannot read an image.");

    const HiresConfig during = sharpen::duringRun({1024, 1024}, xl, card12);
    CHECK(during.enabled && during.mode == UpscaleMode::Latent
          && (imagesize::hiresPassSize({1024, 1024}, during.scale, xl) == Size{1152, 1152}));
    CHECK(!sharpen::duringRun({1536, 1024}, xl, card12).enabled);
}
