#include "../../gallery/ImageMetadata.hpp"
#include "../../gallery/OutputGallery.hpp"
#include "SdPipeline.hpp"
#include "SdUtils.hpp"
#include "SdLoader.hpp"
#include "ModelManager.hpp"
#include "SdScheduler.hpp"
#include "SdTextEncoder.hpp"
#include "SdUNet.hpp"
#include "SdVae.hpp"
#include "Upscaler.hpp"
#include "../ClipTokenizer.hpp"
#include "../../managers/Logger.hpp"
#include "../../inpaint/InpaintMask.hpp"
#include <mutex>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <functional>
#include <memory>
#include <opencv2/opencv.hpp>
#include <chrono>
#include <random>
#include <stop_token>

namespace sd {

namespace {

// Offset added to a per-image seed to source the hires pass-2 noise. Keeps the
// hires draw stream disjoint from the base/batch stream so toggling hires never
// shifts the base pass or later batch images. See the seed contract on the hires
// refinement pass built in runPipeline's per-image loop.
constexpr int64_t kHiresSeedOffset = 0x9E3779B9;  // fixed constant (golden ratio bits)

// Offset added to a per-image seed to source the img2img base-pass noise. The
// usual source image is this app's own txt2img output, and reusing its seed
// (seed lock on) adds back the exact noise that image was denoised from: the
// noise is then correlated with the image and the UNet cannot separate the two
// (blocky / mosaic, crushed-contrast output; QA pass 4, SD 1.5 and SDXL). With
// its own stream, img2img at seed S never shares noise with txt2img at seed S.
// Distinct from kHiresSeedOffset so an img2img + hires run keeps two streams.
constexpr int64_t kImg2ImgSeedOffset = 0x85EBCA6B;  // fixed constant

// ── ScopedLatentResolution ────────────────────────────────────────────────────
// The ONLY sanctioned way to point the context at a latent resolution.
// `ctx` is cache-owned — ModelManager::get() returns a reference into the model
// cache — so any mutation of latent_shape/latent_size MUST be restored, even on
// the exception and cancel paths, or the NEXT generation inherits these dims.
// The destructor guarantees the restore; never set those fields directly.
// In Phase 1 this always sets the native resolution (a no-op re-set); it exists
// so a later hires pass can point ctx at a larger resolution safely.
class ScopedLatentResolution {
public:
    ScopedLatentResolution(GenerationContext& ctx, int latentW, int latentH)
        : ctx_(ctx), savedShape_(ctx.latent_shape), savedSize_(ctx.latent_size) {
        ctx_.latent_shape = {1, 4, latentH, latentW};
        ctx_.latent_size  = 4 * latentW * latentH;
    }
    ~ScopedLatentResolution() {
        ctx_.latent_shape = savedShape_;
        ctx_.latent_size  = savedSize_;
    }
    ScopedLatentResolution(const ScopedLatentResolution&)            = delete;
    ScopedLatentResolution& operator=(const ScopedLatentResolution&) = delete;

private:
    GenerationContext&   ctx_;
    std::vector<int64_t> savedShape_;
    int                  savedSize_;
};

// ── ScopedTimeIds (SDXL only) ──────────────────────────────────────────────────
// The SDXL analogue of ScopedLatentResolution for the one extra piece of
// resolution-dependent state SDXL carries: ctx.time_ids. The UNet's time_ids
// conditioning must match the resolution actually being denoised, so a hires
// pass must swap it to the upscaled pixel resolution and restore on scope exit
// (normal, exception, and cancel) — ctx is cache-owned, so an unrestored
// time_ids would corrupt the NEXT generation. No-op for SD1.5 (time_ids unused).
class ScopedTimeIds {
public:
    // pxW/pxH are the PIXEL dims of the pass being denoised. Convention (diffusers
    // SDXL img2img default): original_size == target_size == that resolution,
    // crop (0,0). Layout matches SdPipeline's native computation:
    // {orig_h, orig_w, crop_top, crop_left, target_h, target_w}.
    ScopedTimeIds(GenerationContext& ctx, bool isXL, int pxW, int pxH)
        : ctx_(ctx), active_(isXL), saved_(ctx.time_ids) {
        if (!active_) return;
        const float w = static_cast<float>(pxW);
        const float h = static_cast<float>(pxH);
        ctx_.time_ids = { h, w, 0.0f, 0.0f, h, w };
    }
    ~ScopedTimeIds() { if (active_) ctx_.time_ids = std::move(saved_); }
    ScopedTimeIds(const ScopedTimeIds&)            = delete;
    ScopedTimeIds& operator=(const ScopedTimeIds&) = delete;

private:
    GenerationContext& ctx_;
    bool               active_;
    std::vector<float> saved_;
};

// Per-image pipeline seams. Both lists are empty in Phase 1; later phases push
// a hires refinement pass / image post-processor without touching the control
// flow in generateOneImage(). A refinement pass maps a latent to a latent (at a
// possibly different resolution); a post-processor maps a decoded image.
using RefinementPass     = std::function<Latent(Latent, GenerationContext&)>;
using ImagePostProcessor = std::function<cv::Mat(cv::Mat)>;

} // namespace

// The one model cache of the process (ModelManager keeps a single model resident).
static ModelManager& modelManager() {
    static ModelManager manager;
    return manager;
}

// Held for the whole of runPipeline(): the pipeline works on a reference into
// the model cache, so nothing may free or replace the model meanwhile.
static std::mutex& pipelineMutex() {
    static std::mutex m;
    return m;
}

static std::atomic<bool> s_inferenceFailureSeen{false};

bool inferenceFailureSeen() { return s_inferenceFailureSeen.load(); }

void releaseLoadedModels() {
    std::lock_guard lk(pipelineMutex());
    modelManager().clear();
}

bool noModelLoaded() {
    std::unique_lock lk(pipelineMutex(), std::try_to_lock);
    return lk.owns_lock() && modelManager().empty();
}

void withLoadedModelsReleased(const std::function<void()>& action) {
    std::lock_guard lk(pipelineMutex());
    modelManager().clear();
    dropLoraInjectors();   // their ONNX metadata describes the files being replaced
    action();
}

// ── DPM++ 2M Karras denoising loop ───────────────────────────────────────────

static Latent denoiseSingleLatent(const std::vector<float>& sigmas,
                                  int num_steps,
                                  const std::vector<float>& alphas_cumprod,
                                  GenerationContext& ctx,
                                  std::atomic<int>*  progressStep,
                                  std::stop_token    stopToken,
                                  int                startStep = 0,
                                  const Latent&      initLatent = {},
                                  const std::vector<float>* keepMask = nullptr) {
    // Inpainting (keepMask: 1 = regenerate, per latent cell) needs the noise of
    // the start again at every step, to put the cells outside the mask back to
    // the source image noised to that step. Same draws, in the same order, as
    // without a mask.
    const bool inpainting = keepMask && !initLatent.empty();
    std::vector<float> startNoise;
    if (inpainting) startNoise.resize(ctx.latent_size);

    std::vector<float> x(ctx.latent_size);
    if (initLatent.empty() || startStep == 0) {
        // txt2img: pure noise at sigmas[0]
        for (int j = 0; j < ctx.latent_size; ++j) {
            const float n = randNormal();
            if (inpainting) startNoise[j] = n;
            x[j] = n * sigmas[0];
        }
    } else {
        // img2img: init latent + noise at the truncated start sigma
        const float sigma0 = sigmas[startStep];
        for (int j = 0; j < ctx.latent_size; ++j) {
            const float n = randNormal();
            if (inpainting) startNoise[j] = n;
            x[j] = initLatent.data[j] + n * sigma0;
        }
    }

    std::vector<float> prev_denoised;
    float h_prev = 0.0f;
    auto tDenoise = Clock::now();

    for (int step = startStep; step < num_steps; ++step) {
        if (stopToken.stop_requested()) {
            Logger::info("Denoising cancelled at step " + std::to_string(step));
            return {};
        }
        float sigma      = sigmas[step];
        float sigma_next = sigmas[step + 1];
        auto  tStep      = Clock::now();

        float c_in = 1.0f / std::sqrt(1.0f + sigma * sigma);
        std::vector<float> x_t(ctx.latent_size);
        for (int j = 0; j < ctx.latent_size; ++j) x_t[j] = x[j] * c_in;

        auto eps = runUNetCFG(x_t, sigma, alphas_cumprod, ctx);
        if (std::isnan(eps[0]) || std::isinf(eps[0]))
            throw UnetNonFiniteError("NaN/Inf in UNet output at step "
                                     + std::to_string(step + 1)
                                     + " (sigma=" + std::to_string(sigma)
                                     + ") — likely fp16 overflow; try reducing guidance scale");

        std::vector<float> denoised(ctx.latent_size);
        for (int j = 0; j < ctx.latent_size; ++j)
            denoised[j] = x[j] - sigma * eps[j];

        const float ratio       = sigma_next / sigma;
        const float coeff       = 1.0f - ratio;
        const bool  is_last     = (sigma_next == 0.0f);
        // Avoid log(sigma/0) = +Inf on the final step; h is unused there anyway.
        const float h           = is_last ? 0.0f : std::log(sigma / sigma_next);

        if (prev_denoised.empty() || is_last) {
            for (int j = 0; j < ctx.latent_size; ++j)
                x[j] = ratio * x[j] + coeff * denoised[j];
        } else {
            const float r = h_prev / h;
            for (int j = 0; j < ctx.latent_size; ++j) {
                float D = (1.0f + 1.0f / (2.0f * r)) * denoised[j]
                        - (1.0f / (2.0f * r)) * prev_denoised[j];
                x[j] = ratio * x[j] + coeff * D;
            }
        }

        prev_denoised = denoised;
        h_prev        = h;

        // Outside the mask: the source image at the noise level this step ends
        // at (none after the last step).
        if (inpainting)
            inpaint::keepOutside(x, initLatent.data, startNoise, sigma_next, *keepMask,
                                 static_cast<int>(x.size() / keepMask->size()));

        {
            float x_mn = 1e9f, x_mx = -1e9f, x_sum = 0.0f;
            bool  nan_seen = false;
            for (float v : x) {
                if (std::isnan(v) || std::isinf(v)) { nan_seen = true; break; }
                x_mn = std::min(x_mn, v); x_mx = std::max(x_mx, v); x_sum += v;
            }
            if (nan_seen)
                Logger::info("  [NaN/Inf] step " + std::to_string(step + 1)
                             + "  σ=" + std::to_string(sigma));
            else
                Logger::info("  step " + std::to_string(step + 1) + "/" + std::to_string(num_steps)
                             + "  σ=" + std::to_string(sigma)
                             + "  lat[" + std::to_string(x_mn) + ", " + std::to_string(x_mx)
                             + "] mean=" + std::to_string(x_sum / static_cast<float>(ctx.latent_size))
                             + "  " + fmtMs(tStep));
        }
        if (progressStep) progressStep->fetch_add(1);
    }

    Logger::info("Denoising complete in " + fmtMs(tDenoise));
    // Carry the latent's resolution out with its data. Read from ctx.latent_shape
    // (the active source of truth, set by ScopedLatentResolution for this pass).
    return Latent{ std::move(x),
                   static_cast<int>(ctx.latent_shape[3]),
                   static_cast<int>(ctx.latent_shape[2]) };
}

// ── Hires helpers ─────────────────────────────────────────────────────────────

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
static const char* hiresModeName(UpscaleMode mode, bool vaeEncoderAvailable) {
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

// ── Per-image generation ──────────────────────────────────────────────────────
// One image of a batch, as an explicit pass sequence:
//   seed → base denoise pass → refinement passes → decode → post-processors → save
// Returns false when the run was cancelled/aborted (caller breaks the batch).
// Ort::Exception is NOT caught here — it propagates to runPipeline's handler so
// cancellation via SetTerminate() is classified there exactly as before.
static bool generateOneImage(GenerationContext& ctx,
                             const std::vector<float>& sigmas,
                             const std::vector<float>& alphas_cumprod,
                             int                num_steps,
                             int                startStep,
                             int64_t            imgSeed,
                             int                nativeLatentW,
                             int                nativeLatentH,
                             const Latent&      initLatent,
                             const std::vector<float>* keepMask,
                             const std::string& outPath,
                             const gallery::GenerationRecord* record,
                             const std::vector<RefinementPass>&     refinements,
                             const std::vector<ImagePostProcessor>& postProcessors,
                             std::atomic<int>*             progressStep,
                             std::stop_token               stopToken,
                             std::atomic<GenerationStage>* stage) {
    // Seed immediately before the base pass. Nothing between here and the first
    // randNormal() draw inside denoiseSingleLatent consumes the RNG. txt2img
    // draws from imgSeed itself; img2img (an init latent is present) draws from
    // its own offset stream, see kImg2ImgSeedOffset.
    seedRng(initLatent.empty() ? imgSeed : imgSeed + kImg2ImgSeedOffset);

    // Point ctx at this pass's resolution (native in Phase 1) for the whole
    // UNet + decode sequence; restored on scope exit incl. exception/cancel.
    ScopedLatentResolution res(ctx, nativeLatentW, nativeLatentH);

    // ── base pass ──
    if (stage) stage->store(GenerationStage::Denoising);
    Latent latent = denoiseSingleLatent(sigmas, num_steps, alphas_cumprod, ctx,
                                        progressStep, stopToken, startStep, initLatent, keepMask);
    if (latent.empty()) return false;             // cancelled/aborted inside denoising
    if (stopToken.stop_requested()) return false;

    {
        float lat_min = 1e9f, lat_max = -1e9f, lat_sum = 0.0f;
        for (float v : latent.data) {
            lat_min = std::min(lat_min, v);
            lat_max = std::max(lat_max, v);
            lat_sum += v;
        }
        Logger::info("Latent stats — min: " + std::to_string(lat_min)
                     + "  max: " + std::to_string(lat_max)
                     + "  mean: " + std::to_string(lat_sum / static_cast<float>(latent.data.size())));
    }

    // ── refinement passes (empty in Phase 1) ──
    for (const auto& pass : refinements) {
        latent = pass(std::move(latent), ctx);
        if (latent.empty() || stopToken.stop_requested()) return false;
    }

    // ── decode ──
    if (stage) stage->store(GenerationStage::DecodingImage);
    cv::Mat img = decodeLatent(latent, ctx);

    // ── image post-processors (empty in Phase 1) ──
    for (const auto& pp : postProcessors) img = pp(std::move(img));

    // ── save ──
    // Normalise separators so cv::imwrite gets a consistent path on Windows.
    std::string normPath = outPath;
    std::replace(normPath.begin(), normPath.end(), '\\', '/');
    // A failed save must surface as a generation error — never report success
    // for an image that is not on disk (disk full, unwritable output dir, ...).
    std::vector<uchar> encBuf;
    if (!cv::imencode(".png", img, encBuf))
        throw std::runtime_error("Could not encode the image as PNG: " + normPath);
    // Generation data, as text chunks in the encoded file. An image without
    // them is still a good image: a failure here is logged, never thrown.
    if (record) {
        try {
            if (!gallery::embedRecord(encBuf, *record))
                Logger::info("[WARN] Generation data not written: unexpected PNG layout: " + normPath);
        } catch (const std::exception& e) {
            Logger::info("[WARN] Generation data not written (" + std::string(e.what()) + "): " + normPath);
        }
    }
    {
        std::ofstream ofs(normPath, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(encBuf.data()),
                  static_cast<std::streamsize>(encBuf.size()));
        ofs.flush();
        if (!ofs)
            throw std::runtime_error("Could not write the image file (check the output "
                                     "directory and free disk space): " + normPath);
    }
    Logger::info("Image saved: " + normPath);
    return true;
}

// ── Main pipeline ─────────────────────────────────────────────────────────────

void runPipeline(const std::string& prompt,
                 const std::string& neg_prompt,
                 const std::string& outputPath,
                 const GenerationParams& params,
                 const std::string& modelDir,
                 std::atomic<int>*             progressStep,
                 std::atomic<int>*             currentImage,
                 std::stop_token               stopToken,
                 std::atomic<GenerationStage>* stage) {
    std::lock_guard pipelineLock(pipelineMutex());
    auto tTotal = Clock::now();

    Logger::info("=== runPipeline ===");
    Logger::info("Working directory: " + std::filesystem::current_path().string());
    Logger::info("Output base: " + outputPath);
    std::filesystem::create_directories(std::filesystem::path(outputPath).parent_path());

    // img2img: read the source image before anything expensive. A missing or
    // unreadable file must fail here, not after a model load that can take a
    // minute. Never fall back to txt2img: the caller asked to edit a specific
    // image and would get an unrelated one reported as success.
    cv::Mat initImg;
    if (!params.initImagePath.empty()) {
        initImg = cv::imread(params.initImagePath, cv::IMREAD_COLOR);
        if (initImg.empty())
            throw std::runtime_error("Could not read the source image for img2img: "
                                     + params.initImagePath);
    }

    // Inpainting: the mask is read here for the same reason. It only means
    // something with a source image.
    cv::Mat maskImg;
    if (!params.maskPath.empty()) {
        if (params.initImagePath.empty())
            throw std::runtime_error("A mask was given without a source image: " + params.maskPath);
        maskImg = cv::imread(params.maskPath, cv::IMREAD_GRAYSCALE);
        if (maskImg.empty())
            throw std::runtime_error("Could not read the mask for inpainting: " + params.maskPath);
    } else if (!params.maskGrey.empty() && !params.initImagePath.empty()
               && params.maskW > 0 && params.maskH > 0
               && params.maskGrey.size() == static_cast<std::size_t>(params.maskW) * params.maskH) {
        maskImg = cv::Mat(params.maskH, params.maskW, CV_8UC1,
                          const_cast<std::uint8_t*>(params.maskGrey.data())).clone();
    }

    // A folder that is not there must be named as such: loadModelConfig() would
    // log "No model.json found - assuming SD 1.5" and the run would then fail on
    // a missing text_encoder.onnx.
    {
        std::error_code ec;
        if (!std::filesystem::is_directory(modelDir, ec))
            throw std::runtime_error("Model folder not found: " + modelDir);
    }

    ModelConfig cfg = loadModelConfig(modelDir);
    const int native_w = cfg.image_w;
    const int native_h = cfg.image_h;
    if (params.width  > 0) cfg.image_w = params.width;
    if (params.height > 0) cfg.image_h = params.height;
    // UNet spatial dimensions are static (batch-only dynamic axes). If the
    // requested resolution produces a different latent size than the model was
    // exported at, revert and warn — the UNet will reject the wrong shape.
    if (cfg.image_w / 8 != native_w / 8 || cfg.image_h / 8 != native_h / 8) {
        Logger::info("[WARN] Requested resolution " + std::to_string(cfg.image_w) + "x" + std::to_string(cfg.image_h)
                     + " incompatible with model native " + std::to_string(native_w) + "x" + std::to_string(native_h)
                     + " (UNet has static spatial dims) — using native resolution.");
        cfg.image_w = native_w;
        cfg.image_h = native_h;
    }
    // Clamp: presets / headless flags can carry 0 or negative values that the UI
    // sliders never produce (0 steps indexes sigmas[-1]; 0 images is a silent no-op).
    const int num_steps  = std::max(params.numSteps, 1);
    const int num_images = std::max(params.numImages, 1);

    Logger::info("Steps: " + std::to_string(num_steps)
                 + "  guidance: " + std::to_string(params.guidanceScale)
                 + "  images: " + std::to_string(num_images)
                 + "  latent: " + std::to_string(cfg.image_w / 8)
                 + "x" + std::to_string(cfg.image_h / 8));
    Logger::info("Prompt: " + prompt);
    Logger::info("Neg:    " + neg_prompt);

    if (stage) stage->store(GenerationStage::LoadingModel);
    GenerationContext& ctx = modelManager().get(cfg, modelDir, params.loras);
    ctx.guidance_scale     = params.guidanceScale;
    ctx.neg_guidance_scale = (params.negativeGuidanceScale > 0.0f)
                               ? params.negativeGuidanceScale
                               : params.guidanceScale;  // 0 → same as guidance_scale (standard CFG)
    ctx.cfg_rescale        = params.cfgRescale;

    if (params.guidanceScale > 12.0f && params.cfgRescale == 0.0f)
        Logger::info("[WARN] guidance_scale=" + std::to_string(params.guidanceScale)
                     + " is high — consider cfg_rescale≈0.7 to reduce oversaturation");

    if (stage) stage->store(GenerationStage::EncodingText);
    auto tEncode = Clock::now();
    // vocab/merges live under models/ next to the executable. Resolve against the
    // executable dir (not cwd) — cwd is not reliably the executable dir on every
    // platform (e.g. a VirtualBox shared folder, where chdir into the share fails).
    const auto modelsDir = resourceDir() / "models";
    ClipTokenizer tokenizer((modelsDir / "vocab.json").string(),
                            (modelsDir / "merges.txt").string());
    // Both prompts cut into chunks of 77 tokens, the same number for the two
    // (docs/10_pipeline/pipeline_orchestration.md).
    const PromptPlans plans = planPrompts(tokenizer, prompt, neg_prompt, ctx);
    if (cfg.type == ModelType::SDXL) {
        ctx.text_embed   = encodeTextSDXL(plans.positive, prompt,     ctx, ctx.embed_shape, ctx.text_embeds_pool);
        ctx.uncond_embed = encodeTextSDXL(plans.negative, neg_prompt, ctx, ctx.embed_shape, ctx.uncond_embeds_pool);
        const float h    = static_cast<float>(cfg.image_h);
        const float w    = static_cast<float>(cfg.image_w);
        ctx.time_ids     = {h, w,
                            static_cast<float>(params.cropTop),
                            static_cast<float>(params.cropLeft),
                            h, w};
    } else {
        ctx.text_embed   = encodeText(plans.positive, prompt,     ctx, ctx.embed_shape);
        ctx.uncond_embed = encodeText(plans.negative, neg_prompt, ctx, ctx.embed_shape);
    }
    Logger::info("Text encoding total: " + fmtMs(tEncode));

    {
        // RMS norm and cosine similarity between cond/uncond embeddings.
        // Near-identical embeddings (sim > 0.99) mean CFG has no effect.
        auto rms = [](const std::vector<float>& v) {
            float s = 0.0f;
            for (float x : v) s += x * x;
            return std::sqrt(s / static_cast<float>(v.size()));
        };
        float dot = 0.0f, na = 0.0f, nb = 0.0f;
        for (size_t i = 0; i < ctx.text_embed.size(); ++i) {
            dot += ctx.text_embed[i] * ctx.uncond_embed[i];
            na  += ctx.text_embed[i] * ctx.text_embed[i];
            nb  += ctx.uncond_embed[i] * ctx.uncond_embed[i];
        }
        const float sim = (na > 0.0f && nb > 0.0f) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0f;
        Logger::info("Embeddings: cond_rms=" + std::to_string(rms(ctx.text_embed))
                     + "  uncond_rms=" + std::to_string(rms(ctx.uncond_embed))
                     + "  cosine_sim=" + std::to_string(sim));
        if (sim > 0.99f) {
            Logger::info("[WARN] cond/uncond embeddings nearly identical"
                         " — CFG will have minimal effect; check prompt and negative prompt");
            // Log first few values at BOS (pos 0) and first content token (pos 1)
            // to determine whether the issue is in input_ids or the ONNX model.
            // embed shape: [1, 77, dim]
            if (!ctx.text_embed.empty() && !ctx.uncond_embed.empty()) {
                const int dim = static_cast<int>(ctx.embed_shape.size() >= 3 ? ctx.embed_shape[2] : 768);
                std::string cond_p0, uncond_p0, cond_p1, uncond_p1;
                for (int d = 0; d < std::min(dim, 4); ++d) {
                    cond_p0   += std::to_string(ctx.text_embed[d])   + " ";
                    uncond_p0 += std::to_string(ctx.uncond_embed[d]) + " ";
                    if (dim + d < (int)ctx.text_embed.size()) {
                        cond_p1   += std::to_string(ctx.text_embed[dim + d])   + " ";
                        uncond_p1 += std::to_string(ctx.uncond_embed[dim + d]) + " ";
                    }
                }
                Logger::info("  embed[pos=0]: cond=[" + cond_p0 + "]  uncond=[" + uncond_p0 + "]");
                Logger::info("  embed[pos=1]: cond=[" + cond_p1 + "]  uncond=[" + uncond_p1 + "]");
            }
        }
    }

    auto alphas_cumprod = buildAlphasCumprod(cfg.T, cfg.beta_start, cfg.beta_end);
    auto sigmas         = buildKarrasSchedule(alphas_cumprod, num_steps);
    Logger::info("Schedule: sigma_max=" + std::to_string(sigmas[0])
                 + "  sigma_min=" + std::to_string(sigmas[num_steps - 1])
                 + "  steps=" + std::to_string(num_steps));

    // img2img: encode the input image once before the per-image loop.
    // sample=false (posterior mean) is deterministic, so the latent is identical
    // across all N images — no need to re-encode per iteration.
    Latent initLatent;
    int startStep = 0;
    if (!params.initImagePath.empty()) {
        if (!ctx.vaeEncoderAvailable) {
            Logger::error("img2img requested but vae_encoder.onnx is not loaded — falling back to txt2img.");
        } else {
            if (stage) stage->store(GenerationStage::EncodingImage);
            const float clampedStrength = std::max(0.0f, std::min(params.strength, 1.0f));
            startStep  = static_cast<int>((1.0f - clampedStrength) * static_cast<float>(num_steps));
            startStep  = std::max(0, std::min(startStep, num_steps - 1));
            initLatent = encodeImage(initImg, cfg.image_w, cfg.image_h, ctx, /*sample=*/false);
            Logger::info("img2img: strength=" + std::to_string(clampedStrength)
                         + "  startStep=" + std::to_string(startStep)
                         + "/" + std::to_string(num_steps));
        }
    }

    // When request_stop() is called on the owning jthread, this callback fires
    // immediately (no polling delay) and aborts any in-progress ORT Run().
    std::stop_callback stopCallback(stopToken, [&ctx]() {
        ctx.run_opts.SetTerminate();
    });

    // Native latent grid; passed to each image so the base pass runs at native
    // resolution. Post-processor seam stays empty (identity) for now.
    const int nativeLatentW = cfg.image_w / 8;
    const int nativeLatentH = cfg.image_h / 8;
    std::vector<ImagePostProcessor> postProcessors;

    // ── Inpainting setup (docs/10_pipeline/inpainting.md) ────────────────────
    // The mask at the size of the image, with its soft edge, and at the size of
    // the latents. The source at the size of the image is kept for the end: the
    // generated image is laid over it through the mask, so what is outside the
    // mask is the source's own pixels, not a trip through the VAE.
    bool inpaintOn = false;
    std::vector<float> inpaintLatentMask;
    if (!maskImg.empty() && !initLatent.empty()) {
        cv::Mat maskResized;
        cv::resize(maskImg, maskResized, {cfg.image_w, cfg.image_h}, 0, 0, cv::INTER_LINEAR);
        if (!maskResized.isContinuous()) maskResized = maskResized.clone();
        const auto painted = inpaint::fromGrey(maskResized.data, cfg.image_w, cfg.image_h);
        if (inpaint::isEmpty(painted)) {
            Logger::info("Inpainting: the mask is empty, the whole image is edited (plain img2img).");
        } else {
            const int radius = inpaint::featherRadius(cfg.image_w, cfg.image_h);
            auto feathered = std::make_shared<std::vector<float>>(
                inpaint::feather(painted, cfg.image_w, cfg.image_h, radius));
            inpaintLatentMask = inpaint::toLatent(*feathered, cfg.image_w, cfg.image_h);
            inpaintOn = true;

            auto sourcePx = std::make_shared<cv::Mat>();
            cv::resize(initImg, *sourcePx, {cfg.image_w, cfg.image_h}, 0, 0, cv::INTER_LINEAR);
            if (!sourcePx->isContinuous()) *sourcePx = sourcePx->clone();
            const int imgW = cfg.image_w, imgH = cfg.image_h;
            postProcessors.push_back([feathered, sourcePx, imgW, imgH](cv::Mat img) {
                // Only the image of the base pass has the size of the mask.
                if (img.cols != imgW || img.rows != imgH || img.type() != sourcePx->type()) return img;
                if (!img.isContinuous()) img = img.clone();
                inpaint::pasteBack(img.data, sourcePx->data, *feathered, imgW, imgH, img.channels());
                return img;
            });

            const auto painted1 = static_cast<double>(std::count(painted.begin(), painted.end(), 1.0f));
            const auto cells    = static_cast<double>(std::count(inpaintLatentMask.begin(),
                                                                 inpaintLatentMask.end(), 1.0f));
            Logger::info("Inpainting: " + std::to_string(std::lround(100.0 * painted1 / static_cast<double>(painted.size())))
                         + " % of the image painted, soft edge " + std::to_string(radius) + " px, "
                         + std::to_string(std::lround(100.0 * cells / static_cast<double>(inpaintLatentMask.size())))
                         + " % of the latent cells regenerated");
        }
    }

    // ── Hires-fix setup ───────────────────────────────────────────────────────
    // Constant across the batch: snapped target dims, the pass-2 sigma schedule,
    // and the truncated step bounds. Arch-agnostic — gated only on hiresCapable
    // (true for SD1.5 and for the dynamic-spatial SDXL export). SDXL adds one
    // thing over SD1.5: per-pass time_ids (see ScopedTimeIds in the pass below).
    bool hiresOn = params.hires.enabled;
    if (hiresOn && !cfg.hiresCapable) {
        // The UI gates on this, but a preset could still carry hires.enabled onto
        // a model whose UNet/VAE decoder is static-shape (any pre-dynamic export,
        // SD1.5 or SDXL). Refuse rather than crash the UNet/decode on the larger
        // latent. hiresCapable is derived from the actual graphs at import time.
        Logger::info("[WARN] Hires fix requested but this model is not hires-capable "
                     "(static-shape UNet/VAE) — ignoring. Re-import to enable hires.");
        hiresOn = false;
    }
    if (hiresOn && inpaintOn) {
        // The mask and the source have the size of the base image; a second
        // pass at another size is not part of inpainting for now.
        Logger::info("Hires fix is not applied to an inpainting run - ignoring.");
        hiresOn = false;
    }
    // Clamp the SDXL hires scale to the VRAM-validated ceiling (see kSdxlMaxHiresScale).
    // The UI slider maxes here too, but a preset could carry a larger factor.
    float hiresScale = params.hires.scale;
    if (hiresOn && cfg.type == ModelType::SDXL && hiresScale > kSdxlMaxHiresScale) {
        Logger::info("[WARN] SDXL hires scale " + std::to_string(hiresScale)
                     + " exceeds the " + std::to_string(kSdxlMaxHiresScale)
                     + " ceiling (measured ~12.2 GB VRAM peak at 1536px on a 12 GB card) — clamping.");
        hiresScale = kSdxlMaxHiresScale;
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
        hiresSigmas  = buildKarrasSchedule(alphas_cumprod, hiresEff);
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

    // Images skipped because their own output was non-finite (see
    // NonFiniteOutputError). Reported once the rest of the batch has run.
    struct SkippedImage { int index; int64_t seed; std::string reason; bool unet; };
    std::vector<SkippedImage> skipped;

    std::exception_ptr denoiseException;
    try {
        for (int i = 0; i < num_images; ++i) {
            if (stopToken.stop_requested()) break;

            if (currentImage) currentImage->store(i + 1);
            if (progressStep) progressStep->store(0);
            // Resolve the seed concretely per image (seed+i for a fixed seed;
            // a fresh randomSeed() draw when unset) so the hires pass can derive
            // its own disjoint stream and random runs stay reproducible from the
            // logged seed. Base output is unchanged: seedRng() applied the same
            // value before, just resolved inside instead of here.
            const int64_t imgSeed = (params.seed >= 0)
                                        ? params.seed + i
                                        : randomSeed();

            // Per-image refinement list. The hires pass owns its noise stream and
            // resolution (see the seed + ScopedLatentResolution contracts inside).
            std::vector<RefinementPass> refinements;
            if (hiresOn) {
                refinements.push_back(
                    [&hiresSigmas, &alphas_cumprod, hiresEff, hiresStart,
                     hiresLatentW, hiresLatentH, imgSeed, progressStep, stopToken, stage,
                     mode = params.hires.mode, &hires = params.hires](Latent base, GenerationContext& c) -> Latent {
                        if (stage) stage->store(GenerationStage::HiresDenoising);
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
                            if (stage) stage->store(GenerationStage::HiresUpscaling);
                            cv::Mat baseImg = decodeLatent(base, c);   // native-res BGR
                            cv::Mat bigImg  = upscaleImage(baseImg, hires.upscaler, {}, stopToken,
                                                           hires.upscalerOnCpu);
                            if (bigImg.empty()) return Latent{};       // cancelled between tiles
                            if (bigImg.cols != hiresPxW || bigImg.rows != hiresPxH)
                                cv::resize(bigImg, bigImg, {hiresPxW, hiresPxH}, 0, 0,
                                           bigImg.cols > hiresPxW ? cv::INTER_AREA : cv::INTER_CUBIC);
                            if (stage) stage->store(GenerationStage::HiresDenoising);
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
                        seedRng(imgSeed + kHiresSeedOffset);
                        // Point ctx at the hires resolution for the pass-2 UNet;
                        // restored on scope exit incl. exception/cancel. decode reads
                        // dims from the returned Latent, not ctx, so it follows suit.
                        ScopedLatentResolution hiresRes(c, up.w, up.h);
                        // SDXL: the pass-2 UNet also needs time_ids matching the
                        // upscaled resolution; swapped + restored the same way.
                        // No-op for SD1.5. (up.w/up.h are latent dims → ×8 = pixels.)
                        ScopedTimeIds hiresTimeIds(c, c.model_type == ModelType::SDXL,
                                                   up.w * 8, up.h * 8);
                        return denoiseSingleLatent(hiresSigmas, hiresEff, alphas_cumprod, c,
                                                   progressStep, stopToken, hiresStart, up);
                    });
            }

            // Multi-image runs write <stem>_N<ext> for every image.
            const std::string outPath = gallery::batchImagePath(outputPath, i + 1, num_images);

            // Generation data of this image, with the values this run uses.
            // No source from the caller: no data (see GenerationParams::source).
            std::optional<gallery::GenerationRecord> record;
            if (params.source) {
                record.emplace();
                record->prompt           = params.source->prompt;
                record->modelId          = params.source->modelId;
                record->modelName        = params.source->modelName;
                record->modelType        = cfg.type == ModelType::SDXL ? "sdxl" : "sd15";
                record->compiledPrompt   = prompt;
                record->compiledNegative = neg_prompt;
                record->seed             = imgSeed;
                record->steps            = num_steps;
                record->cfg              = params.guidanceScale;
                record->negativeCfg      = params.negativeGuidanceScale;
                record->cfgRescale       = params.cfgRescale;
                record->width            = cfg.image_w;
                record->height           = cfg.image_h;
                for (const auto& lora : params.loras)
                    record->loras.push_back(
                        {std::filesystem::path(lora.path).filename().string(), lora.scale});
                if (hiresOn) {
                    record->hires = {true, hiresModeName(params.hires.mode, ctx.vaeEncoderAvailable),
                                     hiresScale, params.hires.strength, params.hires.steps,
                                     hiresLatentW * 8, hiresLatentH * 8, {}, {}};
                    if (record->hires.mode == "upscaler") {
                        record->hires.upscaler     = params.hires.upscaler.id;
                        record->hires.upscalerName = params.hires.upscaler.name;
                    }
                }
                if (!initLatent.empty())
                    record->img2img = {true,
                                       std::filesystem::path(params.initImagePath).filename().string(),
                                       std::max(0.0f, std::min(params.strength, 1.0f)),
                                       inpaintOn};
            }

            Logger::info("--- Image " + std::to_string(i + 1) + "/" + std::to_string(num_images) + " ---");
            bool produced = false;
            try {
                produced = generateOneImage(
                    ctx, sigmas, alphas_cumprod, num_steps, startStep, imgSeed,
                    nativeLatentW, nativeLatentH, initLatent,
                    inpaintOn ? &inpaintLatentMask : nullptr, outPath,
                    record ? &*record : nullptr, refinements, postProcessors, progressStep, stopToken, stage);
            } catch (const NonFiniteOutputError& e) {
                // Content-dependent failure of this image only: nothing was saved
                // for it and ctx was restored by the scoped guards as the stack
                // unwound, so the remaining images run normally.
                Logger::error("Image " + std::to_string(i + 1) + "/" + std::to_string(num_images)
                              + " (seed " + std::to_string(imgSeed) + ") skipped: " + e.what());
                skipped.push_back({i + 1, imgSeed, e.what(),
                                   dynamic_cast<const UnetNonFiniteError*>(&e) != nullptr});
                continue;
            }
            if (!produced) break;  // cancelled or aborted
        }
        Logger::info(stopToken.stop_requested()
                         ? "=== Pipeline cancelled after " + fmtMs(tTotal) + " ==="
                         : "=== Pipeline complete in " + fmtMs(tTotal) + " ===");
    } catch (const Ort::Exception& e) {
        if (stopToken.stop_requested()) {
            Logger::info("Generation cancelled mid-step (ORT terminated).");
        } else {
            // ScopedLatentResolution + ScopedTimeIds have already restored ctx as
            // this exception unwound the stack, so the NEXT generation is clean.
            s_inferenceFailureSeen.store(true);
            const std::string msg = e.what();
            const bool oom = msg.find("Failed to allocate") != std::string::npos
                          || msg.find("out of memory")      != std::string::npos
                          || msg.find("CUDA failure 2")     != std::string::npos
                          || msg.find("ALLOC_FAILED")       != std::string::npos;
            // Pixel-mode hires re-encodes the upscaled image; a static-shape VAE
            // encoder rejects it with an input-shape error on the "image" input.
            // Name the cause instead of surfacing a raw ORT message (mirrors OOM).
            // The refinement pass threw before its ScopedLatentResolution/
            // ScopedTimeIds were constructed, and generateOneImage's native-res
            // guard restores ctx as the stack unwinds — the next generation is clean.
            const bool staticEncoder = msg.find("invalid dimensions for input: image")
                                       != std::string::npos;
            if (oom) {
                // No retry / auto-step-down in v1 — fail cleanly and name the cause.
                Logger::error("Out of GPU memory during inference: " + msg);
                denoiseException = std::make_exception_ptr(std::runtime_error(
                    "Out of GPU memory. If hires fix is on, lower the hires scale or turn "
                    "it off; otherwise reduce the image size or image count."));
            } else if (staticEncoder) {
                Logger::error("Pixel-mode hires: static-shape VAE encoder rejected the "
                              "upscaled image: " + msg);
                denoiseException = std::make_exception_ptr(std::runtime_error(
                    "Pixel-mode hires needs a dynamic-shape VAE encoder, but this model's "
                    "encoder is static. Re-import the model to enable pixel hires, or switch "
                    "the hires upscale mode to latent."));
            } else {
                Logger::error("ORT exception during inference (not a cancellation).");
                denoiseException = std::current_exception();
            }
        }
    }

    if (denoiseException)
        std::rethrow_exception(denoiseException);

    // Skipped images still make the run a failure for the caller (error banner,
    // non-zero headless exit) — after the rest of the batch was generated.
    if (!skipped.empty() && !stopToken.stop_requested()) {
        // Every image failed in the UNet and the import never ran that UNet: the
        // export is the likely culprit, not the seeds. Say so instead of leaving
        // the user to retry seeds on a model that cannot work.
        const bool allUnet = static_cast<int>(skipped.size()) == num_images
            && std::all_of(skipped.begin(), skipped.end(),
                           [](const SkippedImage& s) { return s.unet; });
        if (allUnet && !cfg.unetChecked) {
            Logger::error("UNet NaN on every image and model.json does not record a "
                          "passed UNet check (verification.unet) — suspect the export.");
            throw NonFiniteOutputError(
                skipped.front().reason
                + ". This model's UNet was not checked when it was imported, so the "
                  "export itself may be broken: re-import the model or use another one.");
        }
        if (num_images == 1)
            throw NonFiniteOutputError(skipped.front().reason);
        std::string which, seeds;
        for (const auto& s : skipped) {
            which += (which.empty() ? "" : ", ") + std::to_string(s.index);
            seeds += (seeds.empty() ? "" : ", ") + std::to_string(s.seed);
        }
        const int  saved = num_images - static_cast<int>(skipped.size());
        const bool one   = skipped.size() == 1;
        throw std::runtime_error(
            "Saved " + std::to_string(saved) + " of " + std::to_string(num_images) + " images. "
            + (one ? "Image " : "Images ") + which + (one ? " (seed " : " (seeds ") + seeds
            + ") failed: " + skipped.front().reason);
    }
}

} // namespace sd
