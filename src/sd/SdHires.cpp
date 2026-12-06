#include "SdHires.hpp"
#include "SdControlNet.hpp"
#include "SdDenoise.hpp"
#include "SdScheduler.hpp"
#include "SdUtils.hpp"
#include "SdVae.hpp"
#include "Upscaler.hpp"
#include "../managers/Logger.hpp"
#include "../size/ImageSize.hpp"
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

// Snap a target pixel dimension to the nearest multiple of 64, forced strictly
// greater than the native dimension. We snap /64 for BOTH archs as a validated
// superset: it guarantees a latent divisible by 8 (pixels /64 ⇒ latent /8), which
// covers each arch's actual requirement for skip-connection Concat shapes to line
// up — SD1.5 downsamples the latent 3× and structurally needs latent /8, while
// SDXL downsamples 2× and needs only latent /4 (pixels /32). /64 satisfies both,
// and every GPU-validated SDXL hires size (1280→160, 1536→192) is /64-aligned.
static int snapTo64(int target, int native) {
    int snapped = ((target + 32) / 64) * 64;
    if (snapped <= native) snapped = (native / 64 + 1) * 64;
    return snapped;
}

// The hires mode as run, and as written in the generation data. Pixel and
// Upscaler both need the VAE encoder; without it the latent route runs.
const char* hiresModeName(UpscaleMode mode, bool vaeEncoderAvailable) {
    if (!vaeEncoderAvailable || mode == UpscaleMode::Latent) return "latent";
    return mode == UpscaleMode::Upscaler ? "upscaler" : "pixel";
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
        cv::Mat resized;
        cv::resize(plane, resized, {targetW, targetH}, 0, 0, cv::INTER_LINEAR);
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
    bool hiresOn = params.hires.enabled;
    if (hiresOn && !cfg.hiresCapable) {
        // The UI gates on this, but a preset could still carry hires.enabled onto
        // a model whose UNet/VAE decoder is static-shape (any pre-dynamic export,
        // SD1.5 or SDXL). Refuse rather than crash the UNet/decode on the larger
        // latent. hiresCapable is derived from the actual graphs at import time.
        Logger::warn("Hires fix requested but this model is not hires-capable "
                     "(static-shape UNet/VAE) — ignoring. Re-import to enable hires.");
        hiresOn = false;
    }
    if (hiresOn && (inpaintOn || !params.initImagePath.empty())) {
        // An Edit has the size of its source, and a mask has the size of the
        // base image: no second pass at another size on top of either.
        Logger::info(inpaintOn ? "Hires fix is not applied to an inpainting run - ignoring."
                               : "Hires fix is not applied to an Edit (the image has the size of its source) - ignoring.");
        hiresOn = false;
    }
    // Clamp the SDXL hires scale to the VRAM-validated ceiling (see kSdxlMaxHiresScale).
    // The UI slider maxes here too, but a preset could carry a larger factor.
    float hiresScale = params.hires.scale;
    if (hiresOn && cfg.type == ModelType::SDXL && hiresScale > kSdxlMaxHiresScale) {
        Logger::warn("SDXL hires scale " + std::to_string(hiresScale)
                     + " exceeds the " + std::to_string(kSdxlMaxHiresScale)
                     + " ceiling (measured ~12.2 GB VRAM peak at 1536px on a 12 GB card) — clamping.");
        hiresScale = kSdxlMaxHiresScale;
    }
    // The same ceiling counted in pixels: a base that is larger than the
    // model's own size reaches it at a smaller scale.
    if (hiresOn) {
        const float allowed = imagesize::hiresScaleAllowed({cfg.image_w, cfg.image_h}, hiresScale, cfg.type);
        if (allowed < hiresScale) {
            Logger::info("Hires scale " + std::to_string(hiresScale) + " on a base of "
                         + std::to_string(cfg.image_w) + "x" + std::to_string(cfg.image_h)
                         + " is over the size validated for SDXL: run at " + std::to_string(allowed));
            hiresScale = allowed;
        }
    }
    int hiresLatentW = 0, hiresLatentH = 0, hiresEff = 0, hiresStart = 0;
    std::vector<float> hiresSigmas;
    if (hiresOn) {
        const int hiresPxW = snapTo64(static_cast<int>(std::lround(cfg.image_w * hiresScale)), cfg.image_w);
        const int hiresPxH = snapTo64(static_cast<int>(std::lround(cfg.image_h * hiresScale)), cfg.image_h);
        hiresLatentW = hiresPxW / 8;
        hiresLatentH = hiresPxH / 8;
        hiresEff     = params.hiresEffectiveSteps();
        hiresStart   = params.hiresStartStep();
        hiresSigmas  = buildSchedule(params.schedule, alphas_cumprod, hiresEff);
        if (params.hires.mode == UpscaleMode::Upscaler && ctx.vaeEncoderAvailable
            && params.hires.upscaler.path.empty())
            throw std::runtime_error("Hires mode Upscaler: no upscaler model was given.");
        Logger::info("Hires fix: mode=" + std::string(hiresModeName(params.hires.mode, ctx.vaeEncoderAvailable))
                     + (params.hires.mode == UpscaleMode::Upscaler && ctx.vaeEncoderAvailable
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

Latent runHiresPass(const Latent&             base,
                    const HiresPlan&          plan,
                    int64_t                   imageSeed,
                    const std::vector<float>& alphas_cumprod,
                    const Conditioning&       cond,
                    GenerationContext&        c,
                    const RunHooks&           hooks) {
    const HiresConfig& hires        = plan.config;
    const UpscaleMode  mode         = hires.mode;
    const int          hiresLatentW = plan.latentW;
    const int          hiresLatentH = plan.latentH;

    hooks.setStage(GenerationStage::HiresDenoising);
    const int hiresPxW = hiresLatentW * 8;
    const int hiresPxH = hiresLatentH * 8;
    // Grow the base latent to the snapped hires grid.
    Latent up;
    if (mode == UpscaleMode::Upscaler && c.vaeEncoderAvailable) {
        // Upscaler route: as the Pixel route below, with an upscaler
        // model in place of the plain resize. The model gives its own
        // scale (x4); the result is shrunk to the hires size. The SD
        // model stays loaded: whether the upscaler fits next to it on
        // the GPU is the caller's decision (hires.upscalerOnCpu).
        hooks.setStage(GenerationStage::HiresUpscaling);
        cv::Mat baseImg = decodeLatent(base, c);   // native-res BGR
        cv::Mat bigImg  = upscaleImage(baseImg, hires.upscaler, {}, hooks.stopToken,
                                       hires.upscalerOnCpu);
        if (bigImg.empty()) return Latent{};       // cancelled between tiles
        if (bigImg.cols != hiresPxW || bigImg.rows != hiresPxH)
            cv::resize(bigImg, bigImg, {hiresPxW, hiresPxH}, 0, 0,
                       bigImg.cols > hiresPxW ? cv::INTER_AREA : cv::INTER_CUBIC);
        hooks.setStage(GenerationStage::HiresDenoising);
        up = encodeImage(bigImg, hiresPxW, hiresPxH, c, /*sample=*/false);
    } else if (mode == UpscaleMode::Pixel && c.vaeEncoderAvailable) {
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
        cv::Mat bigImg;
        cv::resize(baseImg, bigImg, {hiresPxW, hiresPxH}, 0, 0, cv::INTER_CUBIC);
        up = encodeImage(bigImg, hiresPxW, hiresPxH, c, /*sample=*/false);
    } else {
        // Latent route (no VAE encoder, or explicitly selected).
        up = upscaleLatent(base, hiresLatentW, hiresLatentH, mode);
    }
    // Latent dims MUST be /8 (pixel dims were snapped to /64):
    // the SD1.5 UNet downsamples 3× and the skip-connection
    // Concat shapes mismatch otherwise.
    assert(up.w % 8 == 0 && up.h % 8 == 0);
    // Own noise source: seed = imgSeed + fixed offset, disjoint
    // from the base/batch RNG stream. The base pass has already
    // consumed all its draws, and the next image reseeds at its
    // own start, so this reseed shifts neither.
    seedRng(imageSeed + kHiresSeedOffset);
    // The pass-2 UNet runs at the hires size. On SDXL its
    // time_ids match that size too (original size == target
    // size, no crop: the diffusers SDXL img2img default).
    // up.w / up.h are latent dims → ×8 = pixels. The decode
    // reads its size from the returned Latent.
    PassGeometry hiresPass{up.w, up.h, {}, {}};
    // ControlNet: the control image at the hires size, so pass 2 keeps to it.
    setControlImage(hiresPass, cond);
    if (c.model_type == ModelType::SDXL)
        hiresPass.time_ids = sdxlTimeIds(up.w * 8, up.h * 8);
    return denoiseLatent(plan.schedule, alphas_cumprod, cond, hiresPass, c, hooks, up);
}

} // namespace sd
