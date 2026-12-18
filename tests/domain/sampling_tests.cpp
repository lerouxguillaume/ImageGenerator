#include "TestSupport.hpp"

#include "sd/core/GenerationParams.hpp"
#include "sampling/SdScheduler.hpp"
#include "sd/core/SdNoise.hpp"
#include "sampling/SdSampler.hpp"
#include "size/ImageSize.hpp"
#include "size/RunPlan.hpp"
#include "preview/LatentPreview.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <string>
#include <vector>

// The steps a run does, as the progress bar counts them: an Edit or an
// inpainting run starts partway down, hires adds its own.
// The size of an image: what a family takes, the named sizes, the size of an
// Edit, the ceiling of the SDXL hires pass.
void testImageSize() {
    using namespace imagesize;
    const ModelType sd = ModelType::SD15, xl = ModelType::SDXL;

    // Nothing asked: the family's own. One side asked: the other is the family's.
    CHECK((effective({0, 0}, sd) == Size{512, 512}));
    CHECK((effective({0, 0}, xl) == Size{1024, 1024}));
    CHECK((effective({768, 0}, sd) == Size{768, 512}));

    // Multiples of 64, to the nearest; sides kept within the family's.
    CHECK((snap({600, 500}, sd) == Size{576, 512}));
    CHECK((snap({608, 500}, sd) == Size{640, 512}));
    CHECK((snap({100, 512}, sd) == Size{256, 512}));
    CHECK((snap({300, 300}, xl) == Size{512, 512}));
    CHECK((snap({4000, 512}, xl) == Size{2048, 512}));
    // A size that can be run is not changed.
    for (ModelType t : {sd, xl})
        for (const NamedSize& n : named(t)) {
            CHECK(snap(n.size, t) == n.size);
            CHECK(n.size.w % kStep == 0 && n.size.h % kStep == 0);
        }
    // Too many pixels: both sides go down, the ratio is kept as far as the
    // rounding allows, and the result is within the count.
    CHECK((snap({1024, 1024}, sd) == Size{1024, 1024}));
    CHECK((snap({2048, 2048}, xl) == Size{1216, 1216}));
    CHECK((snap({1536, 1024}, xl) == Size{1536, 1024}));
    for (int w = 64; w <= 4096; w += 192)
        for (int h = 64; h <= 4096; h += 320)
            for (ModelType t : {sd, xl}) {
                const Size   s = snap({w, h}, t);
                const Limits l = limits(t);
                CHECK(s.w % kStep == 0 && s.h % kStep == 0);
                CHECK(s.w >= l.minSide && s.h >= l.minSide && s.w <= l.maxSide && s.h <= l.maxSide);
                CHECK(s.pixels() <= l.maxPixels);
                CHECK(snap(s, t) == s);
            }

    // The named sizes: the same names in both families, Square first and the
    // family's own; 0 is Square too.
    CHECK(namedIndex({0, 0}, sd) == 0 && namedIndex({512, 512}, sd) == 0);
    CHECK(namedIndex({1024, 1024}, xl) == 0);
    CHECK(namedIndex({512, 768}, sd) == 1 && namedIndex({832, 1216}, xl) == 1);
    CHECK(namedIndex({640, 640}, sd) == -1);
    for (int i = 0; i < kNamedCount; ++i)
        CHECK(std::string(named(sd)[static_cast<size_t>(i)].name) == named(xl)[static_cast<size_t>(i)].name);

    // A change of model: a named size follows its name, any other size stays.
    CHECK((fitFamily({512, 768}, xl) == Size{832, 1216}));
    CHECK((fitFamily({1344, 768}, sd) == Size{768, 448}));
    CHECK((fitFamily({512, 512}, xl) == Size{1024, 1024}));
    CHECK((fitFamily({832, 1216}, xl) == Size{832, 1216}));
    CHECK((fitFamily({640, 640}, xl) == Size{640, 640}));
    CHECK((fitFamily({0, 0}, xl) == Size{0, 0}));
    // A size without a name, the family of before not known (Open in Create):
    // kept when it can be run, else brought inside with its shape (QA pass 20,
    // F5: 1536 x 1024 on SD 1.5 was cut to 1024 x 1024).
    CHECK((fitFamily({1536, 1024}, sd) == forSource(1536, 1024, sd)));
    CHECK((fitFamily({1536, 1024}, sd) == Size{1024, 704}));
    CHECK((fitFamily({1536, 1024}, xl) == Size{1536, 1024}));
    CHECK((fitFamily({600, 500}, sd) == Size{600, 500}));          // run at 576 x 512, kept as typed
    CHECK((fitFamily({320, 320}, xl) == Size{512, 512}));          // under SDXL's smallest side
    // The model changed by hand to the other family: the same image at the
    // new family's scale.
    CHECK((fitFamily({1536, 1024}, sd, xl) == Size{768, 512}));
    CHECK((fitFamily({640, 640}, xl, sd) == Size{1216, 1216}));    // 1280 x 1280 is over SDXL's pixels
    CHECK((fitFamily({640, 384}, xl, sd) == Size{1280, 768}));
    CHECK((fitFamily({1280, 768}, sd, xl) == Size{640, 384}));
    CHECK((fitFamily({512, 768}, xl, sd) == Size{832, 1216}));     // a named size still follows its name
    // By hand to a model of the same family: nothing moves.
    CHECK((fitFamily({640, 640}, sd, sd) == Size{640, 640}));
    CHECK((fitFamily({1024, 1024}, sd, sd) == Size{1024, 1024}));  // SDXL's Square by its numbers, typed on SD 1.5

    // An Edit: the source's size when it can be run, else its ratio.
    CHECK((forSource(512, 768, sd) == Size{512, 768}));
    CHECK((forSource(768, 768, sd) == Size{768, 768}));
    CHECK((forSource(2048, 2048, sd) == Size{1024, 1024}));
    CHECK((forSource(4096, 2048, sd) == Size{1024, 512}));
    CHECK((forSource(1536, 1536, xl) == Size{1216, 1216}));
    CHECK((forSource(1000, 1500, sd) == Size{704, 1024}));
    CHECK((forSource(200, 100, sd) == Size{512, 256}));
    CHECK((forSource(0, 0, xl) == Size{1024, 1024}));

    // Hires: SDXL stops at the pixels of 1536 x 1536; SD 1.5 has no ceiling.
    CHECK(hiresScaleAllowed({1024, 1024}, 1.5f, xl) == 1.5f);
    CHECK(hiresScaleAllowed({1024, 1024}, 1.2f, xl) == 1.2f);
    CHECK(hiresScaleAllowed({1216, 832}, 1.5f, xl) == 1.5f);
    const float large = hiresScaleAllowed({1536, 1024}, 1.5f, xl);
    CHECK(large > 1.22f && large < 1.23f);
    CHECK(hiresScaleAllowed({1024, 1024}, 2.0f, sd) == 2.0f);
    CHECK(hiresScaleAllowed({1536, 1536}, 0.5f, xl) == 1.0f);

    // The scale slider: steps of 0.05, its end a whole step, the end of the
    // track the end itself.
    const auto near = [](float a, float b) { return std::abs(a - b) < 1e-4f; };
    CHECK(near(hiresSliderMax(2.0f), 2.0f) && near(hiresSliderMax(1.5f), 1.5f));
    CHECK(near(hiresSliderMax(large), 1.20f) && near(hiresSliderMax(1.27f), 1.25f));
    CHECK(near(hiresSliderMax(1.0f), 1.05f) && near(hiresSliderMax(1.04f), 1.05f));
    CHECK(near(hiresSliderScale(0.0f, 2.0f), 1.0f) && near(hiresSliderScale(1.0f, 2.0f), 2.0f));
    CHECK(near(hiresSliderScale(0.25f, 2.0f), 1.25f) && near(hiresSliderScale(0.26f, 2.0f), 1.25f));
    CHECK(near(hiresSliderScale(0.28f, 2.0f), 1.30f) && near(hiresSliderScale(0.75f, 2.0f), 1.75f));
    CHECK(near(hiresSliderScale(0.5f, 1.5f), 1.25f) && near(hiresSliderScale(0.5f, 1.2f), 1.10f));
    CHECK(near(hiresSliderScale(-1.0f, 2.0f), 1.0f) && near(hiresSliderScale(3.0f, 1.2f), 1.2f));

    // The size of the second pass: multiples of 64, always above the base.
    CHECK((hiresPassSize({512, 512}, 2.0f, sd) == Size{1024, 1024}));
    CHECK((hiresPassSize({512, 768}, 1.5f, sd) == Size{768, 1152}));
    CHECK((hiresPassSize({512, 768}, 1.25f, sd) == Size{640, 960}));
    CHECK((hiresPassSize({512, 512}, 1.01f, sd) == Size{576, 576}));
    CHECK((hiresPassSize({1024, 1024}, 1.125f, xl) == Size{1152, 1152}));
    CHECK((hiresPassSize({1024, 1024}, 1.5f, xl) == Size{1536, 1536}));
    // SDXL: the scale is first brought under the ceiling in pixels.
    CHECK((hiresPassSize({1536, 1024}, 1.5f, xl) == hiresPassSize({1536, 1024}, 1.2247f, xl)));

    // The second pass does not always have the base's shape: the image is
    // resized by one factor and what is over is cut, never stretched.
    CHECK((coverOf({512, 512}, {768, 768}) == Cover{{768, 768}, 0, 0}));       // same shape: a plain resize
    CHECK((coverOf({768, 512}, {1152, 768}) == Cover{{1152, 768}, 0, 0}));
    CHECK((coverOf({1024, 1024}, {1152, 1152}) == Cover{{1152, 1152}, 0, 0}));
    CHECK((coverOf({768, 512}, {896, 640}) == Cover{{960, 640}, 32, 0}));      // 1.2: 32 px off each side
    CHECK((coverOf({512, 768}, {640, 896}) == Cover{{640, 960}, 0, 32}));
    CHECK((coverOf({96, 64}, {112, 80}) == Cover{{120, 80}, 4, 0}));           // the same in latent cells
    CHECK((coverOf({4096, 4096}, {1152, 1152}) == Cover{{1152, 1152}, 0, 0})); // shrinking (an upscaler's x4)
    CHECK((coverOf({3072, 2048}, {896, 640}) == Cover{{960, 640}, 32, 0}));
    CHECK((coverOf({832, 1216}, {1024, 1472}) == Cover{{1024, 1497}, 0, 12}));
    for (const Size base : {Size{768, 512}, Size{512, 768}, Size{832, 1216}, Size{1344, 768}, Size{640, 448}})
        for (const float scale : {1.1f, 1.2f, 1.3f, 1.5f, 1.7f, 2.0f}) {
            const Size pass = hiresPassSize(base, scale, sd);
            const Cover c = coverOf(base, pass);
            CHECK(c.scaled.w >= pass.w && c.scaled.h >= pass.h);
            CHECK((c.scaled.w == pass.w || c.scaled.h == pass.h));
            CHECK(c.left >= 0 && c.top >= 0 && c.left <= 40 && c.top <= 40);
        }

    // Measured slow: a card of 12 GB or less, more than 768 x 768 on SD 1.5,
    // more than 1152 x 1152 on SDXL.
    const long long card12 = 12282, card16 = 16376;
    CHECK(!hiresPassSlow({768, 768}, sd, card12));
    CHECK(hiresPassSlow({640, 960}, sd, card12));
    CHECK(hiresPassSlow({768, 1152}, sd, card12));
    CHECK(hiresPassSlow({1024, 1024}, sd, 8192));
    CHECK(!hiresPassSlow({1024, 1024}, sd, card16));
    CHECK(!hiresPassSlow({1024, 1024}, sd, 0));      // no card detected: nothing is said
    CHECK(!hiresPassSlow({1152, 1152}, xl, card12));
    CHECK(hiresPassSlow({1216, 1216}, xl, card12));
    CHECK(hiresPassSlow({1536, 1536}, xl, card12));
    CHECK(!hiresPassSlow({1536, 1536}, xl, card16));
    CHECK(!hiresPassSlow({1536, 1536}, xl, 0));
}

// The size a run has and its hires pass (size/RunPlan): the panel, the job
// builder and the pipeline each call these.
void testRunPlan() {
    using namespace imagesize;
    const ModelType sd = ModelType::SD15, xl = ModelType::SDXL;
    const Capable any{true, true, true};          // a model of any size
    const Capable fixedUnet{false, false, true};  // exported at one size
    const Capable fixedEncoder{true, false, true};   // UNet any size, VAE encoder one

    // What the panel asks for: nothing in an Edit or on a model of one size.
    CHECK(!askedOf({768, 512}, true, any) && !askedOf({768, 512}, false, fixedUnet));
    CHECK((askedOf({768, 512}, false, any) == Size{768, 512}));
    CHECK((askedOf({0, 0}, false, any) == Size{0, 0}));   // the model's own

    const auto run = [&](ModelType family, Capable c, Size asked, bool edit, Size source,
                         outpaint::Sides extend = {}) {
        SizeInput in;
        in.family = family; in.own = native(family); in.capable = c;
        in.asked = asked; in.edit = edit; in.source = source; in.extend = extend;
        return runSize(in);
    };
    // Nothing asked: the model's own.
    RunSize r = run(sd, any, {}, false, {});
    CHECK((r.size == Size{512, 512}) && r.from == RunSize::From::Own && !r.fixedByModel);
    // A size asked, as the family can run it.
    r = run(sd, any, {700, 500}, false, {});
    CHECK((r.size == effective({700, 500}, sd)) && r.from == RunSize::From::Asked);
    CHECK((run(xl, any, {832, 1216}, false, {}).size == Size{832, 1216}));
    // A model of one size runs its own, and says so.
    r = run(sd, fixedUnet, {768, 512}, false, {});
    CHECK((r.size == Size{512, 512}) && (r.wanted == Size{768, 512}) && r.fixedByModel);
    // An Edit: the source's size as the family runs it.
    r = run(sd, any, {}, true, {1000, 1500});
    CHECK((r.size == forSource(1000, 1500, sd)) && r.from == RunSize::From::Source);
    // ... the model's own when the source is not known yet, or the VAE encoder has one size.
    CHECK((run(sd, any, {}, true, {}).size == Size{512, 512}));
    r = run(sd, fixedEncoder, {}, true, {1000, 1500});
    CHECK((r.size == Size{512, 512}) && r.fixedByModel);
    r = run(xl, fixedUnet, {}, true, {1000, 1500});
    CHECK((r.size == Size{1024, 1024}) && r.fixedByModel);
    // A size asked wins over the source (the detailer's run on a crop).
    CHECK((run(sd, any, {640, 640}, true, {1000, 1500}).size == Size{640, 640}));
    // An extension: the canvas of outpaint::plan, on a model that can extend.
    r = run(sd, any, {}, true, {512, 512}, {.right = 256});
    CHECK((r.size == outpaint::plan(512, 512, {.right = 256}, sd).canvas) && r.from == RunSize::From::Extended);
    CHECK((r.size == Size{768, 512}));
    r = run(sd, fixedEncoder, {}, true, {512, 512}, {.right = 256});
    CHECK((r.size == Size{512, 512}) && r.from == RunSize::From::Source);
    CHECK(canExtend(any) && !canExtend(fixedEncoder) && !canExtend(fixedUnet));
    // The pipeline asks with the canvas as the source: the same size.
    CHECK((run(sd, any, {}, true, {768, 512}).size == Size{768, 512}));

    // ── The hires pass ──
    const auto near = [](float a, float b) { return std::abs(a - b) < 1e-4f; };
    const auto hires = [&](ModelType family, Capable c, float scale, UpscaleMode mode, Size base,
                           bool edit = false, bool inpaint = false, bool upscaler = true) {
        HiresInput in;
        in.enabled = true; in.scale = scale; in.mode = mode; in.family = family; in.capable = c;
        in.upscalerInstalled = upscaler; in.edit = edit; in.inpaint = inpaint; in.base = base;
        return hiresRun(in);
    };
    HiresRun h = hires(sd, any, 1.5f, UpscaleMode::Pixel, {512, 768});
    CHECK(h.on && h.off == HiresRun::Off::No && h.mode == UpscaleMode::Pixel);
    CHECK(near(h.scale, 1.5f) && (h.pass == Size{768, 1152}) && near(h.sliderMax, 2.0f));
    // Off, with its reason: the model, an inpainting run, an Edit (in that order).
    CHECK(hires(sd, fixedUnet, 1.5f, UpscaleMode::Latent, {512, 512}, true).off == HiresRun::Off::NotCapable);
    CHECK(hires(sd, any, 1.5f, UpscaleMode::Pixel, {512, 512}, true, true).off == HiresRun::Off::Inpaint);
    h = hires(sd, any, 1.5f, UpscaleMode::Pixel, {512, 512}, true);
    CHECK(!h.on && h.off == HiresRun::Off::Edit);
    {
        HiresInput in;
        in.capable = any;   // not asked: off, and no reason
        CHECK(!hiresRun(in).on && hiresRun(in).off == HiresRun::Off::No);
    }
    // The mode: Latent without an encoder of any size, Pixel without an upscaler.
    CHECK(hires(sd, fixedEncoder, 1.5f, UpscaleMode::Pixel, {512, 512}).mode == UpscaleMode::Latent);
    CHECK(hires(sd, fixedEncoder, 1.5f, UpscaleMode::Upscaler, {512, 512}).mode == UpscaleMode::Latent);
    CHECK(hires(sd, any, 1.5f, UpscaleMode::Upscaler, {512, 512}, false, false, false).mode == UpscaleMode::Pixel);
    CHECK(hires(sd, any, 1.5f, UpscaleMode::Upscaler, {512, 512}).mode == UpscaleMode::Upscaler);
    // SDXL: at most 1.5, then under the pixels of 1536 x 1536 on a large base.
    h = hires(xl, any, 2.0f, UpscaleMode::Pixel, {1024, 1024});
    CHECK(near(h.scaleCeiled, 1.5f) && near(h.scale, 1.5f) && (h.pass == Size{1536, 1536}) && near(h.sliderMax, 1.5f));
    h = hires(xl, any, 1.5f, UpscaleMode::Pixel, {1536, 1024});
    CHECK(near(h.scaleCeiled, 1.5f) && h.scale > 1.22f && h.scale < 1.23f && near(h.sliderMax, 1.20f));
    CHECK((h.pass == hiresPassSize({1536, 1024}, 1.5f, xl)));
    // SD 1.5 has no ceiling; a scale under 1 stays as asked (the pass is still larger).
    h = hires(sd, any, 0.8f, UpscaleMode::Pixel, {512, 512});
    CHECK(near(h.scale, 0.8f) && (h.pass == hiresPassSize({512, 512}, 1.0f, sd)));
}

// Live preview: the latent of a step as a small picture, and the slot the
// window picks it up from.
void testLatentPreview() {
    using namespace preview;
    // One pixel per cell, opaque; a latent of zeros is mid grey on SD 1.5.
    const int w = 3, h = 2;
    std::vector<float> latent(static_cast<size_t>(4 * w * h), 0.f);
    Frame f = toFrame(latent, w, h, ModelType::SD15);
    CHECK(f.w == w && f.h == h && f.rgba.size() == static_cast<size_t>(w * h * 4));
    CHECK(f.rgba[0] == 128 && f.rgba[1] == 128 && f.rgba[2] == 128 && f.rgba[3] == 255);

    // The first channel carries the lightness in both families: more of it in
    // one cell makes that pixel lighter, and no other pixel changes.
    for (ModelType type : {ModelType::SD15, ModelType::SDXL}) {
        const Frame flat = toFrame(latent, w, h, type);
        std::vector<float> lit = latent;
        lit[4] = 2.f;                                  // channel 0, cell (1, 1)
        const Frame one = toFrame(lit, w, h, type);
        for (int i = 0; i < w * h; ++i)
            for (int c = 0; c < 3; ++c) {
                const size_t k = static_cast<size_t>(i * 4 + c);
                if (i == 4) CHECK(one.rgba[k] > flat.rgba[k]);
                else        CHECK(one.rgba[k] == flat.rgba[k]);
            }
    }
    // Values out of range are kept in range; one that is not a number is black.
    std::vector<float> wild = latent;
    wild[0] = 1000.f;
    wild[1] = -1000.f;
    wild[2] = std::nanf("");
    f = toFrame(wild, w, h, ModelType::SD15);
    CHECK(f.rgba[0] == 255 && f.rgba[4] == 0 && f.rgba[8] == 0 && f.rgba[11] == 255);
    // A latent that is not 4 planes of w x h gives no frame.
    CHECK(toFrame(latent, w + 1, h, ModelType::SD15).empty());
    CHECK(toFrame({}, 0, 0, ModelType::SDXL).empty());

    // The slot: a frame is given once; a newer one replaces one not picked up;
    // clear() is itself something to pick up (there is nothing to show now).
    Slot slot;
    unsigned seen = 0;
    Frame got;
    CHECK(!slot.take(got, seen));
    slot.put(toFrame(latent, w, h, ModelType::SD15));
    slot.put(toFrame(wild, w, h, ModelType::SD15));
    CHECK(slot.take(got, seen) && got.rgba[0] == 255);
    CHECK(!slot.take(got, seen));
    slot.clear();
    CHECK(slot.take(got, seen) && got.empty());
}

// The samplers: names, the Normal noise levels, and one step of each.
void testSamplers() {
    using namespace sd;
    // Ids go to files and come back; the label is the one other tools write.
    for (Sampler s : kSamplers)
        CHECK(samplerFromId(samplerId(s)) == s);
    for (NoiseSchedule s : kSchedules)
        CHECK(scheduleFromId(scheduleId(s)) == s);
    CHECK(std::size(kSamplers) == static_cast<size_t>(kSamplerCount)
          && std::size(kSchedules) == static_cast<size_t>(kScheduleCount));
    CHECK(samplerFromId("lcm") == Sampler::Lcm && scheduleFromId("sgm_uniform") == NoiseSchedule::SgmUniform);
    CHECK(samplerLabel(Sampler::Euler, NoiseSchedule::SgmUniform) == "Euler SGM Uniform");
    CHECK(samplerLabel(Sampler::Lcm, NoiseSchedule::Normal) == "LCM");
    CHECK(!samplerFromId("") && !samplerFromId("Euler") && !scheduleFromId("exponential"));
    CHECK(samplerLabel(Sampler::DpmPp2M, NoiseSchedule::Karras) == "DPM++ 2M Karras");
    CHECK(samplerLabel(Sampler::EulerA, NoiseSchedule::Normal) == "Euler a");
    CHECK(samplerLabel(Sampler::Euler, NoiseSchedule::Karras) == "Euler Karras");

    // Normal: from the highest level of the model down, each lower than the
    // one before, then 0. Its ends are those of the Karras levels; in between
    // it stays higher (Karras spends more steps at the low levels).
    const auto ab = buildAlphasCumprod(1000, 0.00085f, 0.012f);
    const auto normal = buildNormalSchedule(ab, 20);
    const auto karras = buildKarrasSchedule(ab, 20);
    CHECK(normal.size() == 21 && normal.back() == 0.0f);
    for (size_t i = 0; i + 1 < normal.size(); ++i) CHECK(normal[i] > normal[i + 1]);
    CHECK(std::abs(normal[0] - karras[0]) < 1e-3f && std::abs(normal[19] - karras[19]) < 1e-4f);
    CHECK(normal[10] > karras[10]);
    CHECK(std::abs(normal[0] - 14.6146f) < 1e-2f);
    CHECK(buildNormalSchedule(ab, 1).size() == 2 && buildNormalSchedule(ab, 0).size() == 2);
    CHECK(std::isfinite(buildNormalSchedule(ab, 1)[0]));
    CHECK(buildSchedule(NoiseSchedule::Normal, ab, 7) == buildNormalSchedule(ab, 7));
    CHECK(buildSchedule(NoiseSchedule::Karras, ab, 7) == buildKarrasSchedule(ab, 7));

    // SGM uniform: the same highest level, each lower than the one before,
    // then 0; its last level before 0 is well above Normal's (the lowest mark
    // is left out). Four steps are the timesteps 999, 749.25, 499.5, 249.75.
    const auto sgm = buildSgmUniformSchedule(ab, 4);
    CHECK(sgm.size() == 5 && sgm.back() == 0.0f && std::abs(sgm[0] - normal[0]) < 1e-3f);
    for (size_t i = 0; i + 1 < sgm.size(); ++i) CHECK(sgm[i] > sgm[i + 1]);
    CHECK(sgm[3] > 10.0f * buildNormalSchedule(ab, 4)[3]);
    CHECK(sigmaToTimestep(sgm[1], ab) == 749 && sigmaToTimestep(sgm[2], ab) == 500
          && sigmaToTimestep(sgm[3], ab) == 250);
    CHECK(buildSgmUniformSchedule(ab, 1).size() == 2 && buildSgmUniformSchedule(ab, 0).size() == 2);
    CHECK(buildSchedule(NoiseSchedule::SgmUniform, ab, 7) == buildSgmUniformSchedule(ab, 7));

    // One step. x = clean + sigma * noise; a model that knows the clean image
    // exactly (denoised == clean) must be led to clean + sigmaNext * noise by
    // Euler and by DPM++ 2M, and to the clean image itself by the last step.
    const std::vector<float> clean{0.5f, -1.0f, 2.0f, 0.0f};
    const std::vector<float> eps{1.0f, -0.5f, 0.25f, 2.0f};
    auto noisy = [&](float sigma) {
        std::vector<float> x(clean.size());
        for (size_t i = 0; i < x.size(); ++i) x[i] = clean[i] + sigma * eps[i];
        return x;
    };
    auto close = [](const std::vector<float>& a, const std::vector<float>& b) {
        for (size_t i = 0; i < a.size(); ++i) if (std::abs(a[i] - b[i]) > 1e-4f) return false;
        return a.size() == b.size();
    };
    int draws = 0;
    const std::function<float()> noNoise = [&] { ++draws; return 0.0f; };
    for (Sampler s : {Sampler::Euler, Sampler::DpmPp2M}) {
        SamplerState state;
        std::vector<float> x = noisy(8.0f);
        samplerStep(s, x, clean, 8.0f, 3.0f, state, noNoise);
        CHECK(close(x, noisy(3.0f)));
        samplerStep(s, x, clean, 3.0f, 1.0f, state, noNoise);   // DPM++ 2M: its second-order step
        CHECK(close(x, noisy(1.0f)));
        samplerStep(s, x, clean, 1.0f, 0.0f, state, noNoise);
        CHECK(close(x, clean));
    }
    CHECK(draws == 0);   // neither of them draws noise

    // Euler a: one draw per value on a step that is not the last, none on the
    // last, which ends on the clean image. With no noise drawn it goes lower
    // than the next level (the noise is what brings it back up to it).
    {
        SamplerState state;
        std::vector<float> x = noisy(8.0f);
        samplerStep(Sampler::EulerA, x, clean, 8.0f, 3.0f, state, noNoise);
        CHECK(draws == static_cast<int>(clean.size()));
        const float up   = std::sqrt(9.0f * (64.0f - 9.0f) / 64.0f);
        const float down = std::sqrt(9.0f - up * up);
        CHECK(down < 3.0f && close(x, noisy(down)));
        // The noise added has the size that brings the level back to 3.
        std::vector<float> y = noisy(8.0f);
        samplerStep(Sampler::EulerA, y, clean, 8.0f, 3.0f, state, [] { return 1.0f; });
        for (size_t i = 0; i < y.size(); ++i) CHECK(std::abs(y[i] - (x[i] + up)) < 1e-4f);
        draws = 0;
        samplerStep(Sampler::EulerA, x, clean, down, 0.0f, state, noNoise);
        CHECK(draws == 0 && close(x, clean));
    }

    // LCM: the clean estimate plus fresh noise at the next level, whatever x
    // was; one draw per value, none on the last step, which gives the estimate.
    {
        SamplerState state;
        std::vector<float> x = noisy(8.0f);
        draws = 0;
        samplerStep(Sampler::Lcm, x, clean, 8.0f, 3.0f, state, [&] { ++draws; return 0.5f; });
        CHECK(draws == static_cast<int>(clean.size()));
        for (size_t i = 0; i < x.size(); ++i) CHECK(std::abs(x[i] - (clean[i] + 1.5f)) < 1e-5f);
        samplerStep(Sampler::Lcm, x, clean, 3.0f, 0.0f, state, noNoise);
        CHECK(draws == static_cast<int>(clean.size()) && x == clean);
    }
}

void testRunStepCount() {
    GenerationParams p;
    p.numSteps = 25;
    CHECK(p.baseStartStep() == 0 && p.baseSteps() == 25 && p.totalDenoiseSteps() == 25);
    p.strength = 0.75f;                          // no source image: strength is not used
    CHECK(p.baseSteps() == 25);
    p.initImagePath = "source.png";
    CHECK(p.baseStartStep() == 6 && p.baseSteps() == 19 && p.totalDenoiseSteps() == 19);
    p.strength = 0.0f;                           // one step is always done
    CHECK(p.baseStartStep() == 24 && p.baseSteps() == 1);
    p.strength = 1.0f;
    CHECK(p.baseSteps() == 25);
    p.strength = 0.5f;
    p.hires.enabled  = true;
    p.hires.strength = 0.5f;
    CHECK(p.baseSteps() == 13 && p.totalDenoiseSteps() == 13 + p.hiresExtraSteps());
}

void testNoise() {
    // The engine is the standard one: its 10000th default-seeded output is fixed
    // by the C++ standard, so the stream is the same on every platform.
    {
        std::mt19937_64 e;
        e.discard(9999);
        CHECK(e() == 9981545732273789042ULL);
    }
    const auto draw = [](uint64_t seed, int n) {
        sd::NoiseRng rng(seed);
        std::vector<float> v(static_cast<size_t>(n));
        for (float& x : v) x = rng.normal();
        return v;
    };
    const auto near = [](const std::vector<float>& got, std::initializer_list<double> want) {
        size_t i = 0;
        for (const double w : want)
            if (i >= got.size() || std::abs(got[i++] - w) > 1e-5) return false;
        return true;
    };
    // Pinned values (computed independently of this code): a change of algorithm,
    // or a platform that draws differently, shows here.
    CHECK(near(draw(3, 4), {0.3605925, 1.0168688, -0.5844661, 0.8443027}));
    // The seed is used in full: s and s + 2^32 were the same image with srand().
    CHECK(near(draw(3 + (1ULL << 32), 4), {-1.2667106, -0.4178660, -1.1784006, 3.7746582}));
    CHECK(near(draw(3 + 0x9E3779B9ULL, 4), {-0.6440650, 2.4051967, -1.7402474, 0.0981098}));
    // A drawn seed uses both entropy words, is never negative, and leaves room
    // for the offsets the pipeline adds to it (QA pass 6: unseeded runs never
    // got a seed above 2^32).
    CHECK(sd::seedFromEntropy(0, 0) == 0);
    CHECK(sd::seedFromEntropy(1, 0) == (int64_t{1} << 30));
    CHECK(sd::seedFromEntropy(0, 4) == 1);
    CHECK(sd::seedFromEntropy(0xFFFFFFFFu, 0xFFFFFFFFu) == (int64_t{1} << 62) - 1);
    CHECK(sd::seedFromEntropy(0xFFFFFFFFu, 0xFFFFFFFFu) + 0x9E3779B9LL + 1000 > 0);
    // An Edit's: the same for the same seed and source, another for another of
    // either, never the generation's own, never negative.
    {
        const std::uint8_t red[] = {1, 2, 3, 4, 5, 6}, blue[] = {1, 2, 3, 4, 5, 7};
        const auto markOf = [](const std::uint8_t* px, int w, int h) {
            return sd::imageMark(w, h, static_cast<std::size_t>(w), [px, w](int y) { return px + y * w; });
        };
        const std::uint64_t one = markOf(red, 3, 2), other = markOf(blue, 3, 2);
        CHECK(one == markOf(red, 3, 2) && one != other && one != markOf(red, 2, 3));
        CHECK(sd::editNoiseSeed(3, one) == sd::editNoiseSeed(3, one));
        CHECK(sd::editNoiseSeed(3, one) != sd::editNoiseSeed(3, other));
        CHECK(sd::editNoiseSeed(3, one) != sd::editNoiseSeed(4, one));
        CHECK(sd::editNoiseSeed(3, 0) != 3);
        for (const std::uint64_t mark : {one, other, std::uint64_t{0}, ~std::uint64_t{0}})
            CHECK(sd::editNoiseSeed((std::int64_t{1} << 62) - 1, mark) >= 0);
    }
    // Same seed, same sequence; seed() restarts it, also in the middle of a pair.
    {
        sd::NoiseRng rng(42);
        const float a = rng.normal(), b = rng.normal(), c = rng.normal();
        rng.seed(42);
        CHECK(rng.normal() == a && rng.normal() == b && rng.normal() == c);
        CHECK(draw(42, 3) == (std::vector<float>{a, b, c}));
        CHECK(draw(43, 3) != draw(42, 3));
    }
    // Distribution: mean 0, variance 1, real tails, nothing non-finite.
    {
        const std::vector<float> v = draw(7, 200000);
        double sum = 0.0, sumSq = 0.0, maxAbs = 0.0;
        int beyond3 = 0;
        bool finite = true;
        for (const float x : v) {
            finite = finite && std::isfinite(x);
            sum += x; sumSq += static_cast<double>(x) * x;
            maxAbs = std::max(maxAbs, static_cast<double>(std::abs(x)));
            if (std::abs(x) > 3.0f) ++beyond3;
        }
        const double mean = sum / static_cast<double>(v.size());
        const double var  = sumSq / static_cast<double>(v.size()) - mean * mean;
        CHECK(finite);
        CHECK(std::abs(mean) < 0.01 && std::abs(var - 1.0) < 0.01);
        CHECK(maxAbs > 4.0 && maxAbs < 7.0);
        CHECK(beyond3 > 400 && beyond3 < 700);      // expected 0.27 % = 540
    }
}

// ── Scheduler ─────────────────────────────────────────────────────────────────
void testScheduler() {
    const auto ac = sd::buildAlphasCumprod(1000, 0.00085f, 0.012f);
    CHECK(ac.size() == 1000);
    for (int steps : {-3, 0, 1, 2, 25, 50}) {
        const auto sig = sd::buildKarrasSchedule(ac, steps);
        CHECK(sig.size() == static_cast<size_t>(std::max(steps, 1)) + 1);
        CHECK(sig.back() == 0.0f);
        for (size_t i = 0; i < sig.size(); ++i) {
            CHECK(std::isfinite(sig[i]));
            if (i > 0) CHECK(sig[i] < sig[i - 1]);   // strictly decreasing
        }
    }
}

// ── The same numbers in C++ and in the engine's Python ───────────────────────
// The engine has its own port of the schedules and the samplers
// (engine/sampling.py). Both are held to one file of fixed cases,
// tests/engine/sampling_parity.json: this test checks the C++ against it,
// tests/engine/test_sampling.py the Python. The file is written from the C++
// (`domain_tests models sampling --debug-write-parity`), after a change of a
// schedule or a sampler that is wanted.
namespace {

using nlohmann::json;

// Fixed values with no pattern a step could hide behind: no random number,
// the same on every computer.
std::vector<float> parityValues(int count, int salt) {
    std::vector<float> out(static_cast<std::size_t>(count));
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = static_cast<float>(static_cast<int>((i * 37 + static_cast<std::size_t>(salt) * 101) % 199) - 99) / 64.0f;
    return out;
}

json parityCases() {
    const auto ab = sd::buildAlphasCumprod(1000, 0.00085f, 0.012f);
    json schedules = json::array();
    for (const NoiseSchedule kind : sd::kSchedules)
        for (const int steps : {1, 4, 20, 30}) {
            const std::vector<float> sigmas = sd::buildSchedule(kind, ab, steps);
            std::vector<int> timesteps;
            for (std::size_t i = 0; i + 1 < sigmas.size(); ++i) timesteps.push_back(sd::sigmaToTimestep(sigmas[i], ab));
            schedules.push_back({{"schedule", sd::scheduleId(kind)}, {"steps", steps}, {"sigmas", sigmas},
                                 {"timesteps", timesteps}});
        }
    // Five steps of each sampler down a schedule's own levels, the estimate
    // of each step given, and the noise of each step for the samplers that
    // draw some (fixed values too, a block per step that drew); what x is
    // after each.
    json runs = json::array();
    for (const Sampler sampler : sd::kSamplers)
        for (const NoiseSchedule kind : {NoiseSchedule::Karras, NoiseSchedule::SgmUniform}) {
            const std::vector<float> sigmas = sd::buildSchedule(kind, ab, 5);
            std::vector<float>       x      = parityValues(8, 0);
            for (float& v : x) v *= sigmas[0];
            json estimates = json::array(), after = json::array(), noises = json::array();
            const json start = x;
            sd::SamplerState state;
            for (int step = 0; step < 5; ++step) {
                const std::vector<float> denoised = parityValues(8, step + 1);
                const auto               at       = static_cast<std::size_t>(step);
                const std::vector<float> noise    = parityValues(8, step + 11);
                std::size_t              drawn    = 0;
                sd::samplerStep(sampler, x, denoised, sigmas[at], sigmas[at + 1], state,
                                [&] { return noise[drawn++]; });
                if (drawn > 0) noises.push_back(noise);
                estimates.push_back(denoised);
                after.push_back(x);
            }
            runs.push_back({{"sampler", sd::samplerId(sampler)}, {"schedule", sd::scheduleId(kind)},
                            {"sigmas", sigmas}, {"x", start}, {"denoised", estimates}, {"noise", noises},
                            {"after", after}});
        }
    return {{"about", "Fixed cases of the schedules and the samplers, written from the C++ by "
                      "`domain_tests models sampling --debug-write-parity`; never edited by hand."},
            {"schedules", schedules}, {"runs", runs}};
}

// The two math libraries (and a compiler that joins a multiply and an add)
// round differently, and five steps add their roundings up: one part in a
// hundred thousand, and as much of 1 for the values near 0. Measured between
// this C++ (glibc) and the Python port on 2026-12-18: 6 parts in ten million
// on a Karras level (pow), 1.4 in a million on a latent after three steps of
// DPM++ 2M. A wrong coefficient is a hundredth or more.
bool parityClose(const json& a, const json& b) {
    if (a.is_array()) {
        if (!b.is_array() || a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
            if (!parityClose(a[i], b[i])) return false;
        return true;
    }
    if (a.is_number_float() || b.is_number_float()) {
        const double x = a.get<double>(), y = b.get<double>();
        return std::abs(x - y) <= 1e-5 * std::max({std::abs(x), std::abs(y), 1.0});
    }
    return a == b;
}

} // namespace

void testSamplingParity() {
    const fs::path file  = fs::path(ENGINE_SOURCE_DIR) / "tests" / "engine" / "sampling_parity.json";
    const json     cases = parityCases();
    if (g_writeParity) {
        std::ofstream(file, std::ios::binary) << cases.dump(1) << "\n";
        std::cout << "written: " << file.string() << "\n";
        return;
    }
    std::ifstream in(file, std::ios::binary);
    CHECK(in.good());
    if (!in.good()) return;
    const json kept = json::parse(in, nullptr, false);
    CHECK(kept.is_object() && kept.contains("schedules") && kept.contains("runs"));
    if (!kept.is_object()) return;
    // The levels and the latents to the rounding; the timesteps and the names as they are.
    CHECK(kept["schedules"].size() == cases["schedules"].size() && kept["runs"].size() == cases["runs"].size());
    for (const char* part : {"schedules", "runs"})
        for (std::size_t i = 0; i < std::min(kept[part].size(), cases[part].size()); ++i) {
            const bool same = parityClose(kept[part][i], cases[part][i]);
            if (!same) std::cerr << "  " << part << " " << i << ": " << cases[part][i].value("schedule", "") << "\n";
            CHECK(same);
        }
}
