#include "TestSupport.hpp"

#include "controllers/GenerationJobBuilder.hpp"
#include "size/ImageSize.hpp"

#include <cstdint>
#include <string>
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

    // ── The LoRAs ticked ──────────────────────────────────────────────────────
    {
        using jobbuilder::tickedLoras;
        const std::vector<std::string> files = {"a.safetensors", "b.safetensors", "c.safetensors"};
        const auto two = tickedLoras(files, {true, false, true}, {0.5f, 0.7f, 1.2f});
        CHECK(two.size() == 2);
        if (two.size() == 2)
            CHECK(two[0] == (LoraEntry{"a.safetensors", 0.5f}) && two[1] == (LoraEntry{"c.safetensors", 1.2f}));
        // Lists of other lengths: no strength is 1, a tick with no file is nothing.
        const auto shortLists = tickedLoras(files, {false, true}, {});
        CHECK(shortLists.size() == 1 && shortLists[0] == (LoraEntry{"b.safetensors", 1.0f}));
        CHECK(tickedLoras({"a.safetensors"}, {true, true, true}, {0.3f}).size() == 1);
        CHECK(tickedLoras(files, {}, {}).empty() && tickedLoras({}, {true}, {1.0f}).empty());
        // A tick on a file the list does not show (the other family's) is kept
        // by the panel and left out of the run.
        const auto oneShown = tickedLoras(files, {true, true, true}, {0.5f, 0.7f, 1.2f}, {false, true, false});
        CHECK(oneShown.size() == 1 && oneShown[0] == (LoraEntry{"b.safetensors", 0.7f}));
        CHECK(tickedLoras(files, {true, true, true}, {}, {false}).size() == 2);   // past the end: shown
        CHECK(tickedLoras(files, {true, false, true}, {}, {false, true, false}).empty());
    }

    // A model that can do everything, a plain request.
    const auto base = [] {
        Request r;
        r.prompt         = "a cat";
        r.negativePrompt = "blurry";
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
        CHECK(b.job.loraCompatible && b.job.params.numSteps == 25);
        CHECK(b.job.params.seed == 42 && b.seed.value == 42 && !b.seed.drawn);
        CHECK(b.job.params.source && b.job.params.source->modelId == "m"
              && b.job.params.source->modelName == "Model M");
        CHECK(b.job.params.control.modelDir == "controlnet/canny" && b.job.params.control.strength == 0.8f
              && b.job.params.control.detectorDir == "detectors");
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
        CHECK(b.job.params.loras.empty() && !b.job.loraCompatible);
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
}
