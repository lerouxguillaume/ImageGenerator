#include "SdHires.hpp"
#include "../../failure/Failure.hpp"
#include "../../family/ModelFamily.hpp"
#include "SdControlNet.hpp"
#include "SdDenoise.hpp"
#include "../../sampling/SdScheduler.hpp"
#include "SdUNet.hpp"
#include "SdUtils.hpp"
#include "SdVae.hpp"
#include "Upscaler.hpp"
#include "../../gpu/GpuMemoryMonitor.hpp"
#include "../../managers/Logger.hpp"
#include "../../size/ImageSize.hpp"
#include "../../size/RunPlan.hpp"
#include <cassert>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

namespace sd {

namespace {

// Offset added to a per-image seed to source the hires pass-2 noise. Keeps the
// hires draw stream disjoint from the base/batch stream so toggling hires never
// shifts the base pass or later batch images. See the seed contract in
// runHiresPass().
constexpr int64_t kHiresSeedOffset = 0x9E3779B9;  // fixed constant (golden ratio bits)

} // namespace

// The hires mode as run, and as written in the generation data. Pixel and
// Upscaler both need the VAE encoder; without it the latent route runs.
const char* hiresModeName(UpscaleMode mode, bool vaeEncoderAvailable) {
    if (!vaeEncoderAvailable || mode == UpscaleMode::Latent) return "latent";
    return mode == UpscaleMode::Upscaler ? "upscaler" : "pixel";
}

// `src` brought to targetW x targetH without being stretched: resized by one
// factor for both sides, what is over cut half on each side
// (imagesize::coverOf). The size of the second pass does not always have the
// base's shape; with the same shape this is the plain resize.
static cv::Mat resizeToCover(const cv::Mat& src, int targetW, int targetH, int interpolation) {
    const imagesize::Cover cover = imagesize::coverOf({src.cols, src.rows}, {targetW, targetH});
    cv::Mat resized;
    cv::resize(src, resized, {cover.scaled.w, cover.scaled.h}, 0, 0, interpolation);
    if (cover.scaled.w == targetW && cover.scaled.h == targetH) return resized;
    return resized(cv::Rect(cover.left, cover.top, targetW, targetH)).clone();
}

// An image brought to the size of the pass, with the filter that suits the
// way it goes (an upscaler's result is often larger than the pass).
static cv::Mat resizeToPass(const cv::Mat& src, int targetW, int targetH) {
    if (src.cols == targetW && src.rows == targetH) return src;
    return resizeToCover(src, targetW, targetH, src.cols > targetW ? cv::INTER_AREA : cv::INTER_CUBIC);
}

// Bilinear per-channel upscale of a [1,4,h,w] latent to a new latent grid.
// v1 implements UpscaleMode::Latent only; future Pixel/Esrgan modes will decode
// → upscale in pixel space → re-encode instead, and branch here.
static Latent upscaleLatent(const Latent& src, int targetW, int targetH, UpscaleMode mode) {
    (void)mode;  // only UpscaleMode::Latent exists today
    const int srcPlane = src.w * src.h;
    const int dstPlane = targetW * targetH;
    std::vector<float> out(static_cast<size_t>(4) * dstPlane);
    for (int c = 0; c < 4; ++c) {
        cv::Mat plane(src.h, src.w, CV_32F,
                      const_cast<float*>(src.data.data()) + static_cast<size_t>(c) * srcPlane);
        const cv::Mat resized = resizeToCover(plane, targetW, targetH, cv::INTER_LINEAR);
        std::memcpy(out.data() + static_cast<size_t>(c) * dstPlane, resized.ptr<float>(),
                    sizeof(float) * static_cast<size_t>(dstPlane));
    }
    return Latent{ std::move(out), targetW, targetH };
}

HiresPlan planHires(const GenerationParams&   params,
                    const ModelConfig&        cfg,
                    const GenerationContext&  ctx,
                    bool                      inpaintOn,
                    const std::vector<float>& alphas_cumprod) {
    // The rules are imagesize::hiresRun, which the settings panel shows. The
    // mode was decided by jobbuilder::build (the panel's, the selected model's
    // capabilities); what the run records stays params.hires.mode.
    imagesize::HiresInput in;
    in.enabled = params.hires.enabled;
    in.scale   = params.hires.scale;
    in.mode    = params.hires.mode;
    in.family  = cfg.type;
    in.capable = {cfg.hiresCapable, cfg.pixelHiresCapable, cfg.vaeEncoderAvailable};
    in.edit    = !params.initImagePath.empty();
    in.inpaint = inpaintOn;
    in.base    = {cfg.image_w, cfg.image_h};
    const imagesize::HiresRun run = imagesize::hiresRun(in);
    const bool hiresOn = run.on;
    switch (run.off) {
        case imagesize::HiresRun::Off::NotCapable:
            // A preset or a command can carry hires onto a model whose UNet or
            // VAE decoder has a fixed shape (read from the graphs at import):
            // refused rather than crash on the larger latent.
            Logger::warn("Hires fix requested but this model is not hires-capable "
                         "(static-shape UNet/VAE) — ignoring. Re-import to enable hires.");
            break;
        case imagesize::HiresRun::Off::Inpaint:
            // A mask has the size of the base image: no second pass on top.
            Logger::info("Hires fix is not applied to an inpainting run - ignoring.");
            break;
        case imagesize::HiresRun::Off::Edit:
            Logger::info("Hires fix is not applied to an Edit (the image has the size of its source) - ignoring.");
            break;
        case imagesize::HiresRun::Off::No:
            break;
    }
    if (hiresOn && run.scaleCeiled < params.hires.scale)
        Logger::warn("SDXL hires scale " + std::to_string(params.hires.scale)
                     + " exceeds the " + std::to_string(modelfamily::of(cfg.type).hiresScaleCeiling)
                     + " ceiling (measured ~12.2 GB VRAM peak at 1536px on a 12 GB card) — clamping.");
    if (hiresOn && run.scale < run.scaleCeiled)
        Logger::info("Hires scale " + std::to_string(run.scaleCeiled) + " on a base of "
                     + std::to_string(cfg.image_w) + "x" + std::to_string(cfg.image_h)
                     + " is over the size validated for SDXL: run at " + std::to_string(run.scale));
    const float hiresScale = run.scale;
    int hiresLatentW = 0, hiresLatentH = 0, hiresEff = 0, hiresStart = 0;
    std::vector<float> hiresSigmas;
    if (hiresOn) {
        // Each side to a multiple of 64, above the base's (imagesize::hiresPassSize).
        const imagesize::Size pass = run.pass;
        const int hiresPxW = pass.w;
        const int hiresPxH = pass.h;
        hiresLatentW = hiresPxW / 8;
        hiresLatentH = hiresPxH / 8;
        hiresEff     = params.hiresEffectiveSteps();
        hiresStart   = params.hiresStartStep();
        hiresSigmas  = buildSchedule(params.schedule, alphas_cumprod, hiresEff);
        if (params.hires.mode == UpscaleMode::Upscaler && ctx.hasVaeEncoder()
            && params.hires.upscaler.path.empty())
            throw failure::Error(failure::input("Hires mode Upscaler: no upscaler model was given."));
        Logger::info("Hires fix: mode=" + std::string(hiresModeName(params.hires.mode, ctx.hasVaeEncoder()))
                     + (params.hires.mode == UpscaleMode::Upscaler && ctx.hasVaeEncoder()
                            ? " (" + params.hires.upscaler.id
                                  + (params.hires.upscalerOnCpu ? ", on the CPU)" : ")")
                            : std::string())
                     + "  scale=" + std::to_string(hiresScale)
                     + "  target=" + std::to_string(hiresPxW) + "x" + std::to_string(hiresPxH)
                     + " (latent " + std::to_string(hiresLatentW) + "x" + std::to_string(hiresLatentH) + ")"
                     + "  strength=" + std::to_string(params.hires.strength)
                     + "  pass2 steps=" + std::to_string(hiresEff - hiresStart)
                     + "/" + std::to_string(hiresEff));
    }

    HiresPlan plan;
    plan.on       = hiresOn;
    plan.scale    = hiresScale;
    plan.latentW  = hiresLatentW;
    plan.latentH  = hiresLatentH;
    plan.schedule = {std::move(hiresSigmas), hiresEff, hiresStart, params.sampler};
    plan.config   = params.hires;
    return plan;
}

// The second half of the pass: `up`, the image at the size of the pass,
// denoised again.
static Latent refine(const Latent&             up,
                     const HiresPlan&          plan,
                     int64_t                   imageSeed,
                     const std::vector<float>& alphas_cumprod,
                     const Conditioning&       cond,
                     GenerationContext&        c,
                     const RunHooks&           hooks,
                     NoiseRng&                 noise) {
    // Latent dims MUST be /8 (pixel dims were snapped to /64):
    // the SD1.5 UNet downsamples 3× and the skip-connection
    // Concat shapes mismatch otherwise.
    assert(up.w % 8 == 0 && up.h % 8 == 0);
    // Own noise source: seed = imgSeed + fixed offset, disjoint
    // from the base/batch RNG stream. The base pass has already
    // consumed all its draws, and the next image reseeds at its
    // own start, so this reseed shifts neither.
    seedRng(noise, imageSeed + kHiresSeedOffset);
    // The pass-2 UNet runs at the hires size. On SDXL its
    // time_ids match that size too (original size == target
    // size, no crop: the diffusers SDXL img2img default).
    // up.w / up.h are latent dims → ×8 = pixels. The decode
    // reads its size from the returned Latent.
    PassGeometry hiresPass{up.w, up.h, {}, {}, {}};
    // ControlNet: the control image at the hires size, so pass 2 keeps to it.
    setControlImage(hiresPass, cond);
    // A prompt per region: the same regions on the larger grid.
    setRegionWeights(hiresPass, cond);
    if (c.model_type == ModelType::SDXL)
        hiresPass.time_ids = sdxlTimeIds(up.w * 8, up.h * 8);
    return denoiseLatent(plan.schedule, alphas_cumprod, cond, hiresPass, c, hooks, noise, up);
}

Latent runHiresPass(const Latent&             base,
                    const HiresPlan&          plan,
                    int64_t                   imageSeed,
                    const std::vector<float>& alphas_cumprod,
                    const Conditioning&       cond,
                    GenerationContext&        c,
                    const RunHooks&           hooks,
                    NoiseRng&                 noise) {
    const HiresConfig& hires        = plan.config;
    const UpscaleMode  mode         = hires.mode;
    const int          hiresLatentW = plan.latentW;
    const int          hiresLatentH = plan.latentH;

    hooks.setStage(GenerationStage::HiresDenoising);
    const int hiresPxW = hiresLatentW * 8;
    const int hiresPxH = hiresLatentH * 8;
    // Grow the base latent to the snapped hires grid.
    Latent up;
    if (mode == UpscaleMode::Upscaler && c.hasVaeEncoder()) {
        // Upscaler route: as the Pixel route below, with an upscaler
        // model in place of the plain resize. The model gives its own
        // scale (x4); the result is shrunk to the hires size. The SD
        // model stays loaded: whether the upscaler fits next to it on
        // the GPU is the caller's decision (hires.upscalerOnCpu). What
        // the base pass cut the pool into is given back first: the
        // upscaler then meets the model as it is between two runs.
        hooks.setStage(GenerationStage::HiresUpscaling);
        cv::Mat baseImg = decodeLatent(base, c, /*giveBack=*/true);   // native-res BGR
        // Nothing fails when it still does not fit, the tiles crawl: the
        // log says why and what avoids it. A window run had its question.
        if (!hires.upscalerOnCpu && hires.upscaler.vramMb > 0
            && gpu::fits(gpu::readGpuMemory(), hires.upscaler.vramMb) == gpu::Fit::No)
            Logger::warn("Hires: the upscaler (about " + std::to_string(hires.upscaler.vramMb)
                         + " MB) does not fit beside the model on the card; the upscale may be very slow"
                           " (on the CPU: --hires-upscaler-cpu)");
        cv::Mat bigImg  = upscaleImage(baseImg, hires.upscaler, {}, hooks.stopToken,
                                       hires.upscalerOnCpu);
        if (bigImg.empty()) return Latent{};       // cancelled between tiles
        bigImg = resizeToPass(bigImg, hiresPxW, hiresPxH);
        hooks.setStage(GenerationStage::HiresDenoising);
        up = encodeImage(c.requireVaeEncoder(), bigImg, hiresPxW, hiresPxH, c, /*sampleWith=*/nullptr,
                         /*beforeHiresPass=*/true);
    } else if (mode == UpscaleMode::Pixel && c.hasVaeEncoder()) {
        // Pixel route: decode base → sharp bicubic RGB upscale →
        // re-encode. The re-encoded latent is ON-manifold and sharp,
        // so pass 2 adds detail. (Latent-space bilinear is off-manifold
        // and the VAE amplifies it into a blocky/blurry grid — measurably
        // worse than a plain bicubic upscale, hence not the default.)
        // Requires a DYNAMIC-shape VAE encoder. A static-shape encoder
        // (any pre-dynamic-encoder export) rejects the upscaled image with
        // an ORT input-shape error; that propagates out and becomes a clean,
        // named error at the runPipeline catch (see the "static VAE encoder"
        // branch) — NO silent fall back to latent, which would violate the
        // reproducibility contract (output must match the requested mode).
        // In-app this path is unreachable: the UI gates the Pixel option on
        // pixel_hires_capable. The guard remains for presets / headless runs.
        cv::Mat baseImg = decodeLatent(base, c);   // native-res BGR
        const cv::Mat bigImg = resizeToPass(baseImg, hiresPxW, hiresPxH);
        up = encodeImage(c.requireVaeEncoder(), bigImg, hiresPxW, hiresPxH, c, /*sampleWith=*/nullptr,
                         /*beforeHiresPass=*/true);
    } else {
        // Latent route (no VAE encoder, or explicitly selected).
        up = upscaleLatent(base, hiresLatentW, hiresLatentH, mode);
    }
    return refine(up, plan, imageSeed, alphas_cumprod, cond, c, hooks, noise);
}

Latent runHiresPassOnImage(const cv::Mat&            image,
                           const HiresPlan&          plan,
                           int64_t                   imageSeed,
                           const std::vector<float>& alphas_cumprod,
                           const Conditioning&       cond,
                           GenerationContext&        c,
                           const RunHooks&           hooks,
                           NoiseRng&                 noise) {
    const int hiresPxW = plan.latentW * 8;
    const int hiresPxH = plan.latentH * 8;
    hooks.setStage(GenerationStage::EncodingImage);
    const Latent up = encodeImage(c.requireVaeEncoder(), resizeToPass(image, hiresPxW, hiresPxH), hiresPxW, hiresPxH,
                                  c, /*sampleWith=*/nullptr, /*beforeHiresPass=*/true);
    if (hooks.cancelled()) return Latent{};
    hooks.setStage(GenerationStage::HiresDenoising);
    return refine(up, plan, imageSeed, alphas_cumprod, cond, c, hooks, noise);
}

} // namespace sd
