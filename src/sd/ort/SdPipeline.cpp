#include "../../gallery/ImageFile.hpp"
#include "../../family/ModelFamily.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../gallery/OutputGallery.hpp"
#include "../../gallery/RecordNote.hpp"
#include "SdPipeline.hpp"
#include "SdPipelineImage.hpp"
#include "../engine/EngineRun.hpp"
#include "SdControlNet.hpp"
#include "ControlImage.hpp"
#include "SdDenoise.hpp"
#include "SdHires.hpp"
#include "SdRun.hpp"
#include "SdRunOutput.hpp"
#include "SdRunSources.hpp"
#include "SdUtils.hpp"
#include "LoadStopped.hpp"
#include "../core/OrtFailure.hpp"
#include "OrtFailureError.hpp"
#include "../../failure/Failure.hpp"
#include "SdLoader.hpp"
#include "ModelManager.hpp"
#include "../../sampling/SdScheduler.hpp"
#include "../../sampling/SdSampler.hpp"
#include "SdTextEncoder.hpp"
#include "SdUNet.hpp"
#include "SdVae.hpp"
#include "../../prompt/ClipTokenizer.hpp"
#include "../../managers/Logger.hpp"
#include "../../inpaint/InpaintMask.hpp"
#include "../../outpaint/OutpaintPlan.hpp"
#include "../../region/RegionPlan.hpp"
#include "../../sheet/ContactSheet.hpp"
#include "../../size/ImageSize.hpp"
#include "../../size/RunPlan.hpp"
#include <fstream>
#include <mutex>
#include <filesystem>
#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <opencv2/core.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <chrono>
#include <optional>
#include <stop_token>
#include <variant>

// runPipelineImpl() is the order of a run: prepareRun() (everything before the
// first denoising step), then the images. What a run reads before its model is
// loaded is SdRunSources, its text SdTextEncoder, what it writes SdRunOutput;
// the two passes are SdDenoise (the denoising loop) and SdHires (the hires pass).

namespace sd {

namespace {

// Per-image pipeline seams: the hires pass is a refinement pass, the paste-back
// of inpainting a post-processor, and neither touches the control flow in
// generateOneImage(). A refinement pass maps a latent to a latent (at a
// possibly different resolution); a post-processor maps a decoded image.
// (ImagePostProcessor: SdRunSources.hpp.)
using RefinementPass = std::function<Latent(Latent, GenerationContext&, NoiseRng&)>;

} // namespace

// Skipped images still make the run a failure for the caller (error banner,
// non-zero headless exit) — after the rest of the batch was generated.
[[noreturn]] void throwForSkipped(const std::vector<SkippedImage>& skipped, int num_images, bool unetChecked) {
    // Every image failed in the UNet and the import never ran that UNet: the
    // export is the likely culprit, not the seeds. Say so instead of leaving
    // the user to retry seeds on a model that cannot work.
    const bool allUnet = static_cast<int>(skipped.size()) == num_images
        && std::all_of(skipped.begin(), skipped.end(),
                       [](const SkippedImage& s) { return s.unet; });
    if (allUnet && !unetChecked) {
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

struct PipelineState {
    // The model cache (ModelManager keeps a single model resident), with the
    // LoRA injectors of its files.
    ModelManager      models;
    // Held for the whole of a run: the run works on a reference into the
    // model cache, so nothing may free or replace the model meanwhile.
    std::mutex        mutex;
    std::atomic<bool> inferenceFailureSeen{false};
    // The engine, which runs the models of this version's import (EngineRun.hpp).
    // Under the same mutex: one model on the card, the engine's or the cache's.
    EngineSide        engine;
};

Pipeline::Pipeline() : state_(std::make_unique<PipelineState>()) {}
Pipeline::~Pipeline() = default;

bool Pipeline::inferenceFailureSeen() const { return state_->inferenceFailureSeen.load(); }
void Pipeline::markInferenceFailureSeen() { state_->inferenceFailureSeen.store(true); }
void Pipeline::profileSessions(const std::string& prefix) { state_->models.profileSessions(prefix); }

void Pipeline::useEngine(engine::Launch launch, engine::Times times) {
    std::lock_guard lk(state_->mutex);
    state_->engine.python = launch.command.empty() ? std::filesystem::path() : std::filesystem::path(launch.command.front());
    state_->engine.client = std::make_unique<engine::Client>(std::move(launch), times);
    state_->engine.mayHoldModel = false;
}

void Pipeline::startEngine(std::stop_token stop) {
    EngineSide& side = state_->engine;
    std::lock_guard starting(side.starting);
    if (!side.client || side.paused) return;
    std::error_code ec;
    if (side.python.empty() || !std::filesystem::exists(side.python, ec)) return;
    // What it answers is logged by the client and told to onEngineState.
    (void)side.client->start(std::move(stop));
}

void Pipeline::resetEngine() {
    if (state_->engine.client) state_->engine.client->reset();
}

void Pipeline::onEngineState(std::function<void(engine::State, const std::string& why)> told) {
    engine::Client* client = state_->engine.client.get();
    if (!client) return;
    if (!told) {
        client->onState({});
        return;
    }
    client->onState([client, told = std::move(told)](engine::State state) {
        told(state, state == engine::State::Unusable ? client->whyUnusable() : std::string());
    });
}

void Pipeline::withEngineStopped(const std::function<void()>& action) {
    EngineSide& side = state_->engine;
    {
        std::lock_guard lk(state_->mutex);
        std::lock_guard starting(side.starting);
        side.paused = true;
        if (side.client) side.client->stop();
        side.mayHoldModel = false;
    }
    // Whatever the action's ending, the engine is given back.
    struct Resume {
        Pipeline&   pipeline;
        EngineSide& side;
        ~Resume() {
            {
                std::lock_guard lk(pipeline.state_->mutex);
                std::lock_guard starting(side.starting);
                side.paused = false;
            }
            pipeline.resetEngine();
            pipeline.startEngine();
        }
    } resume{*this, side};
    action();
}

void Pipeline::releaseModels() {
    std::lock_guard lk(state_->mutex);
    state_->models.clear();
    state_->engine.releaseModel();
}

bool Pipeline::noModelLoaded() {
    std::unique_lock lk(state_->mutex, std::try_to_lock);
    return lk.owns_lock() && state_->models.empty() && !state_->engine.holdsModel();
}

cv::Mat upscaleOnEngine(Pipeline& pipeline, const cv::Mat& bgr, const upscale::UpscalerInfo& upscaler,
                        UpscaleProgress progress, std::stop_token stopToken, bool onCpu) {
    PipelineState&  state = pipeline.state();
    std::lock_guard lk(state.mutex);   // the card has one user at a time
    return upscaleThroughEngine(state.engine, bgr, upscaler, progress, std::move(stopToken), onCpu);
}

void Pipeline::withModelsReleased(const std::function<void()>& action) {
    std::lock_guard lk(state_->mutex);
    state_->models.clear();
    state_->models.forgetFiles();   // their ONNX metadata describes the files being replaced
    state_->engine.releaseModel();  // on Windows a folder with an open file cannot be renamed
    action();
}

// ── Per-image generation ──────────────────────────────────────────────────────
// One image of a batch, as an explicit pass sequence:
//   seed → base denoise pass → refinement passes → decode → post-processors → save
// Returns false when the run was cancelled/aborted (caller breaks the batch).
// Ort::Exception is NOT caught here — it propagates to runPipeline's handler so
// cancellation via SetTerminate() is classified there exactly as before.
struct ImageJob {
    int64_t                          noiseSeed = 0;      // of the base pass
    std::string                      outPath;
    const gallery::GenerationRecord* record = nullptr;   // null = no generation data
    cv::Mat*                         into = nullptr;     // set: the image goes here and no file is written
    bool                             basePass = true;    // false: the refinement pass starts from a finished image
};

static bool generateOneImage(GenerationContext&         ctx,
                             const Conditioning&        cond,
                             const PassGeometry&        basePass,
                             const DenoiseSchedule&     baseSchedule,
                             const std::vector<float>&  alphas_cumprod,
                             const ImageJob&            job,
                             const Latent&              initLatent,
                             const std::vector<float>*  keepMask,
                             const std::vector<RefinementPass>&     refinements,
                             const std::vector<ImagePostProcessor>& postProcessors,
                             const RunHooks&            hooks,
                             NoiseRng&                  noise,
                             const DebugDumps&          debug) {
    // Seed immediately before the base pass. Nothing between here and the first
    // draw inside denoiseLatent consumes the RNG.
    seedRng(noise, job.noiseSeed);

    // ── base pass ──
    Latent latent;
    if (job.basePass) {
        hooks.setStage(GenerationStage::Denoising);
        latent = denoiseLatent(baseSchedule, alphas_cumprod, cond, basePass, ctx,
                               hooks, noise, initLatent, keepMask);
        if (latent.empty()) return false;             // cancelled/aborted inside denoising
        if (hooks.cancelled()) return false;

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

    // ── refinement passes ──
    for (const auto& pass : refinements) {
        latent = pass(std::move(latent), ctx, noise);
        if (latent.empty() || hooks.cancelled()) return false;
    }

    if (!debug.latentPath.empty() && latent.w > 0 && latent.h > 0)
        writeNpy(debug.latentPath, latent.data,
                 {1, latent.data.size() / (static_cast<std::size_t>(latent.w) * static_cast<std::size_t>(latent.h)),
                  static_cast<std::size_t>(latent.h), static_cast<std::size_t>(latent.w)});

    // ── decode ──
    hooks.setStage(GenerationStage::DecodingImage);
    cv::Mat img = decodeLatent(latent, ctx, /*giveBack=*/true);

    // ── image post-processors ──
    for (const auto& pp : postProcessors) img = pp(std::move(img));

    // ── save ──
    if (job.into) *job.into = std::move(img);
    else          saveImage(img, job.outPath, job.record, hooks.notes);
    return true;
}

// ── Main pipeline ─────────────────────────────────────────────────────────────

// What prepareRun() leaves for the images of a run: the loaded model, and what
// is the same for every image.
struct PreparedRun {
    GenerationContext*              ctx = nullptr;   // the cached model (PipelineState::models)
    ModelConfig                     cfg;             // the model's, at the size of the run
    int                             numSteps  = 1;
    int                             numImages = 1;
    Conditioning                    cond;
    PassGeometry                    basePass;
    std::vector<float>              alphasCumprod;
    DenoiseSchedule                 baseSchedule;
    InpaintSetup                    inpainting;
    std::vector<ImagePostProcessor> postProcessors;
    Latent                          initLatent;      // an Edit's source, encoded; empty = from noise
    uint64_t                        sourceMark = 0;  // that source's imageMark
    HiresPlan                       hires;
    // What the generation data of each image records besides the settings.
    controlnet::ImageSpec           controlSpec;
    outpaint::Sides                 added;
    std::vector<region::Region>     regions;
    float                           regionBase = 0.0f;
};

// Everything of a run before its first denoising step, in the order that says
// a refusal soonest: the files read and checked, the size, the control image,
// then the model load, the text, the ControlNet, the source encoded. Nothing
// when the run was stopped on the way (the reason is logged). Called with the
// pipeline's mutex held.
static std::optional<PreparedRun> prepareRun(PipelineState&          state,
                                             const RunRequest&       request,
                                             const RunHooks&         hooks,
                                             const MemoryImages*     memory,
                                             Clock::time_point       tTotal) {
    const std::string&      prompt     = request.prompt;
    const std::string&      neg_prompt = request.negativePrompt;
    const GenerationParams& params     = request.params;
    const std::string&      modelDir   = request.modelDir;
    const std::stop_token&  stopToken  = hooks.stopToken;

    PreparedRun run;
    ModelConfig&                 cfg            = run.cfg;
    Conditioning&                cond           = run.cond;
    PassGeometry&                basePass       = run.basePass;
    std::vector<float>&          alphas_cumprod = run.alphasCumprod;
    DenoiseSchedule&             baseSchedule   = run.baseSchedule;
    Latent&                      initLatent     = run.initLatent;
    controlnet::ImageSpec&       controlSpec    = run.controlSpec;
    std::vector<region::Region>& regions        = run.regions;

    SourceImages sources = readSourceImages(params, memory);
    requireLoraFiles(params.loras);

    // A folder that is not there must be named as such: loadModelConfig() would
    // log "No model.json found - assuming SD 1.5" and the run would then fail on
    // a missing text_encoder.onnx.
    {
        std::error_code ec;
        if (!std::filesystem::is_directory(modelDir, ec))
            throw failure::Error(failure::input("Model folder not found: " + modelDir));
    }

    cfg = loadModelConfig(modelDir).orThrow();
    // The engine's folders went their own way before this (runPipelineImpl).
    // Said here: the loader would fail on a text_encoder.onnx that is not there.
    if (cfg.format == model_format::kEngine)
        throw failure::Error(failure::input(
            "This is not built yet for a model of this version's import: the new image engine makes an image "
            "from a prompt, with a second pass at a larger size or not, or from an image as a whole, with "
            "LoRAs, for now."));
    if (cfg.format != model_format::kOnnx)
        throw failure::Error(failure::input("This model's folder is of a format this version of the app does not know ("
                                            + std::to_string(cfg.format) + ")."));
    // An edit on a model that cannot encode an image: said before the load,
    // which can take a minute (the same test as the loader's).
    if (!sources.init.empty()
        && (!cfg.vaeEncoderAvailable
            || !std::filesystem::exists(std::filesystem::path(modelDir) / "vae_encoder.onnx")))
        throw failure::Error(failure::input(kNoVaeEncoderMessage));
    if (params.control.enabled()) checkControl(params.control, cfg.type);
    // The model is loaded, and its sessions warmed up, at its own size
    // whatever the size of the run: a warm-up at a large size leaves the VAE
    // encoder holding memory the steps then lack (SD 1.5 at 1024 x 1024 on a
    // 12 GB card: 12 s per step and a decode that does not fit).
    const ModelConfig modelCfg = cfg;
    // Outpainting: from here the source is the larger canvas and the run an
    // inpainting run on it. Not for a run on an image in memory.
    const outpaint::Sides added = memory ? outpaint::Sides{} : extendSources(sources, params, cfg);
    applyRequestedSize(cfg, params, sources.init, added.any());
    // Clamp: headless flags can carry 0 or negative values that the UI
    // sliders never produce (0 steps indexes sigmas[-1]; 0 images is a silent no-op).
    const int num_steps  = std::max(params.numSteps, 1);
    const int num_images = memory ? 1 : std::max(params.numImages, 1);

    Logger::info("Steps: " + std::to_string(num_steps)
                 + "  guidance: " + std::to_string(params.guidanceScale)
                 + "  images: " + std::to_string(num_images)
                 + "  latent: " + std::to_string(cfg.image_w / 8)
                 + "x" + std::to_string(cfg.image_h / 8));
    Logger::info("Prompt: " + prompt);
    Logger::info("Neg:    " + neg_prompt);

    // A prompt per region: each region is
    // run with its own text followed by the prompt. Checked here, before the
    // model is loaded. Not for an Edit of an image in memory (the detailer
    // redraws one face with the image's prompt).
    // The numbers as the generation data keeps them: the image is then made
    // again from its data exactly.
    if (!memory || memory->sharpen)
        for (const region::Region& r : params.regions) regions.push_back(region::rounded(r));
    const float regionBase = regions.empty() ? 0.0f : region::rounded(params.regionBase);
    region::check(regions, regionBase).orThrow();
    std::vector<std::string> regionTexts;
    for (std::size_t i = 0; i < regions.size(); ++i) {
        regionTexts.push_back(region::textOf(prompt, regions[i]));
        Logger::info("Region " + std::to_string(i + 1) + ": " + region::describe(regions[i]));
    }

    // At strength 0 a ControlNet's corrections are all zero: the image is the
    // plain one, so the ControlNet is not loaded or run at all.
    const bool controlRuns = params.control.enabled() && params.control.strength > 0.0f;
    // The control image is made here, before the model is loaded: a detector
    // that is not there, or a photo with no pose in it, stops the run in a
    // second and not after a load that can take a minute. `controlSpec` is what
    // the generation data records: the spec with its detector named.
    controlSpec = params.control.image;
    cv::Mat controlImage;
    if (controlRuns) {
        const std::string& detectorDir = params.control.detectorDir;
        controlSpec = resolveControlSpec(params.control.image, detectorDir);
        if (std::holds_alternative<controlnet::PoseOf>(controlSpec))
            hooks.setStage(GenerationStage::DetectingPose);
        if (std::holds_alternative<controlnet::DepthOf>(controlSpec))
            hooks.setStage(GenerationStage::EstimatingDepth);
        if (const auto* canny = std::get_if<controlnet::CannyEdges>(&controlSpec))
            Logger::info("ControlNet: edges of the image (canny " + std::to_string(canny->low)
                         + " / " + std::to_string(canny->high) + ") at "
                         + std::to_string(cfg.image_w) + "x" + std::to_string(cfg.image_h));
        controlImage = makeControlImage(sources.control, controlSpec, cfg.image_w, cfg.image_h,
                                        {detectorDir, stopToken});
    }

    // A stop before the denoising: between the steps below, each of which
    // runs to its end once started (the stop callback that ends an ONNX
    // Runtime call is made only before the denoising).
    const auto stoppedBefore = [&](const char* step) {
        if (!hooks.cancelled()) return false;
        Logger::info(std::string("=== Pipeline cancelled before ") + step + " after " + fmtMs(tTotal) + " ===");
        return true;
    };
    if (stoppedBefore("the model load")) return std::nullopt;

    hooks.setStage(GenerationStage::LoadingModel);
    // The load checks the stop between its sessions (LoadStopped.hpp).
    GenerationContext* loaded = nullptr;
    try {
        loaded = &state.models.get(modelCfg, modelDir, params.loras, stopToken);
    } catch (const LoadStopped&) {
        Logger::info("=== Pipeline cancelled during the model load after " + fmtMs(tTotal) + " ===");
        return std::nullopt;
    }
    GenerationContext& ctx = *loaded;
    run.ctx = loaded;
    if (stoppedBefore("the text")) return std::nullopt;
    // What this run conditions the UNet with, and the size of its base pass.
    // Both are local to the run: `ctx` is the cached model and keeps none of it.
    cond.guidance_scale     = params.guidanceScale;
    cond.neg_guidance_scale = (params.negativeGuidanceScale > 0.0f)
                                ? params.negativeGuidanceScale
                                : params.guidanceScale;  // 0 → same as guidance_scale (standard CFG)
    cond.cfg_rescale        = params.cfgRescale;
    basePass = PassGeometry{cfg.image_w / 8, cfg.image_h / 8, {}, {}, {}};
    // What this run does about its text (TextReuse.hpp): the same two prompts
    // as the last run with this model are not encoded again, and on SDXL the
    // text encoders (about 3.3 GB on the card, used for a fraction of a
    // second) leave the card once the text is there.
    const bool     isSdxl   = cfg.type == ModelType::SDXL;
    const TextStep textStep = planTextStep(
        ctx.keptText, prompt, neg_prompt,
        {ctx.textEncodersReleased, isSdxl, ctx.textEncodersOnGpu, controlRuns}, regionTexts);
    // A new text and the encoders released by an earlier run: they are loaded
    // again. The ControlNet of that run goes first: the two do not fit on a
    // 12 GB card together with the SDXL UNet.
    if (textStep.reload) {
        releaseControl(ctx);
        try {
            state.models.reloadTextEncoders(ctx, cfg, modelDir, params.loras, stopToken);
        } catch (const LoadStopped&) {
            Logger::info("=== Pipeline cancelled while the text encoders loaded, after " + fmtMs(tTotal) + " ===");
            return std::nullopt;
        }
    }

    if (params.guidanceScale > 12.0f && params.cfgRescale == 0.0f)
        Logger::warn("guidance_scale=" + std::to_string(params.guidanceScale)
                     + " is high — consider cfg_rescale≈0.7 to reduce oversaturation");

    hooks.setStage(GenerationStage::EncodingText);
    auto tEncode = Clock::now();
    if (textStep.reuse) {
        takeKeptText(ctx.keptText, cond);
        Logger::info("Text: the same prompts as the last run, not encoded again");
    } else {
        encodePrompts(prompt, neg_prompt, regionTexts, cfg, ctx, cond);
        keepText(ctx.keptText, prompt, neg_prompt, regionTexts, cond);
        Logger::info("Text encoding total: " + fmtMs(tEncode));
    }
    if (!regions.empty()) {
        cond.region_areas = regions;
        cond.region_base  = regionBase;
        setRegionWeights(basePass, cond);
        // What a step costs: the negative prompt's run (none at guidance 1),
        // one per region, and the main prompt's where it has a weight.
        const bool uncondRuns = !(cond.guidance_scale == 1.0f && cond.neg_guidance_scale == 1.0f);
        const int  runs = static_cast<int>(regions.size()) + (basePass.region_weights.restUsed ? 1 : 0)
                        + (uncondRuns ? 1 : 0);
        Logger::info("Regions: " + std::to_string(regions.size()) + ", "
                     + (basePass.region_weights.restUsed
                            ? "the main prompt alone at " + std::to_string(regionBase)
                              + " and where no region is"
                            : std::string("the main prompt alone not run"))
                     + ": " + std::to_string(runs) + " UNet runs per step");
    }
    if (isSdxl)
        basePass.time_ids = sdxlTimeIds(cfg.image_w, cfg.image_h, params.cropTop, params.cropLeft);
    logEmbeddingStats(cond, params.debug.condPath);
    if (textStep.release) releaseTextEncoders(ctx);
    if (stoppedBefore("the ControlNet")) return std::nullopt;

    // ControlNet: its session is loaded next to the model's, or the one of an
    // earlier run released when this run has none. After the text encoders
    // have left: on SDXL theirs is the room the ControlNet takes.
    if (params.control.enabled() && !controlRuns)
        Logger::info("ControlNet: strength 0, not run");
    if (controlRuns) {
        cond.control = prepareControl(params.control, std::move(controlImage), ctx);
        setControlImage(basePass, cond);
    } else {
        releaseControl(ctx);
    }
    if (stoppedBefore("the source image")) return std::nullopt;

    alphas_cumprod = buildAlphasCumprod(cfg.T, cfg.beta_start, cfg.beta_end);
    baseSchedule = DenoiseSchedule{buildSchedule(params.schedule, alphas_cumprod, num_steps), num_steps, 0,
                                   params.sampler};
    Logger::info("Sampler: " + samplerLabel(params.sampler, params.schedule));
    Logger::info("Schedule: sigma_max=" + std::to_string(baseSchedule.sigmas[0])
                 + "  sigma_min=" + std::to_string(baseSchedule.sigmas[num_steps - 1])
                 + "  steps=" + std::to_string(num_steps));

    // Inpainting: the mask, and with a fill the source to encode in its place.
    // Post-processors of the decoded image (inpainting adds one).
    run.inpainting = prepareInpainting(
        sources.mask, sources.init, !params.initImagePath.empty() && ctx.hasVaeEncoder(),
        cfg.image_w, cfg.image_h, params.maskFill, params.maskFillColour,
        // An extension with no soft edge asked: its own, wider than a painted area's.
        added.any() && params.maskFeather < 0 ? outpaint::featherRadius(cfg.image_w, cfg.image_h)
                                              : params.maskFeather);
    const InpaintSetup& inpainting = run.inpainting;
    if (inpainting.on) run.postProcessors.push_back(inpainting.pasteBack);

    // img2img: encode the input image once before the per-image loop.
    // The posterior mean (no sampling) is deterministic, so the latent is identical
    // across all N images — no need to re-encode per iteration.
    if (!params.initImagePath.empty()) {
        if (!ctx.hasVaeEncoder()) {
            // Never an image made from the prompt alone in the place of the
            // edit that was asked for (and, for a redrawn part, pasted into it).
            throw failure::Error(failure::input(kNoVaeEncoderMessage));
        } else {
            hooks.setStage(GenerationStage::EncodingImage);
            const float clampedStrength = std::max(0.0f, std::min(params.strength, 1.0f));
            const int startStep = params.baseStartStep();   // the bar counts with the same rule
            baseSchedule.startStep = startStep;
            initLatent = encodeImage(ctx.requireVaeEncoder(),
                                     inpainting.filledSource.empty() ? sources.init : inpainting.filledSource,
                                     cfg.image_w, cfg.image_h, ctx);
            run.sourceMark = imageMark(sources.init.cols, sources.init.rows,
                                       sources.init.cols * sources.init.elemSize(),
                                       [&sources](int y) { return sources.init.ptr<std::uint8_t>(y); });
            Logger::info("img2img: strength=" + std::to_string(clampedStrength)
                         + "  startStep=" + std::to_string(startStep)
                         + "/" + std::to_string(num_steps));
        }
    }

    if (stoppedBefore("the denoising")) return std::nullopt;

    // Constant across the batch: whether the hires pass runs, its size and schedule.
    run.hires      = planHires(params, cfg, ctx.hasVaeEncoder(), inpainting.on, alphas_cumprod);
    if (memory && memory->sharpen && !run.hires.on)
        throw failure::Error(failure::input("This model cannot sharpen an image: it runs one size. Re-import the model."));
    run.numSteps   = num_steps;
    run.numImages  = num_images;
    run.added      = added;
    run.regionBase = regionBase;
    return run;
}

// The run itself. `memory` null: the run of Pipeline::run(), its images saved
// from `outputPath`. Set: the run of runPipelineOnImage(), one image, handed
// back in memory->result and not saved. True when every image asked for was
// made (Pipeline::run).
static bool runPipelineImpl(PipelineState&     state,
                            const RunRequest&  request,
                            const RunHooks&    hooks,
                            MemoryImages*      memory) {
    std::lock_guard pipelineLock(state.mutex);
    const std::string&      prompt     = request.prompt;
    const std::string&      neg_prompt = request.negativePrompt;
    const std::string&      outputPath = request.outputPath;
    const GenerationParams& params     = request.params;
    const std::stop_token& stopToken = hooks.stopToken;
    auto tTotal = Clock::now();

    Logger::info("=== runPipeline ===");
    Logger::info("Working directory: " + std::filesystem::current_path().string());
    if (memory) {
        Logger::info("Source and result in memory (" + std::to_string(memory->source.cols) + "x"
                     + std::to_string(memory->source.rows) + ")");
    } else {
        Logger::info("Output base: " + outputPath);
        std::filesystem::create_directories(std::filesystem::path(outputPath).parent_path());
    }

    // A model of this version's import is the engine's (EngineRun.hpp); an
    // ONNX folder goes on below. A model.json that cannot be read is said by
    // prepareRun, as before. A run on an image in memory (the faces fixed, an
    // image sharpened) is not the engine's yet: prepareRun refuses it.
    if (!memory) {
        if (const auto peek = readModelConfig(request.modelDir); peek && peek.value().format == model_format::kEngine) {
            state.models.clear();   // one model on the card
            return runThroughEngine(state.engine, request, hooks, loadModelConfig(request.modelDir).orThrow());
        }
    }
    state.engine.releaseModel();

    std::optional<PreparedRun> prepared = prepareRun(state, request, hooks, memory, tTotal);
    if (!prepared) return false;   // stopped before the denoising
    GenerationContext&                     ctx            = *prepared->ctx;
    const ModelConfig&                     cfg            = prepared->cfg;
    const int                              num_steps      = prepared->numSteps;
    const int                              num_images     = prepared->numImages;
    const Conditioning&                    cond           = prepared->cond;
    const PassGeometry&                    basePass       = prepared->basePass;
    const std::vector<float>&              alphas_cumprod = prepared->alphasCumprod;
    const DenoiseSchedule&                 baseSchedule   = prepared->baseSchedule;
    const InpaintSetup&                    inpainting     = prepared->inpainting;
    const std::vector<ImagePostProcessor>& postProcessors = prepared->postProcessors;
    const Latent&                          initLatent     = prepared->initLatent;
    const HiresPlan&                       hires          = prepared->hires;
    const controlnet::ImageSpec&           controlSpec    = prepared->controlSpec;
    const outpaint::Sides&                 added          = prepared->added;
    const std::vector<region::Region>&     regions        = prepared->regions;
    const float                            regionBase     = prepared->regionBase;


    // When request_stop() is called on the owning jthread, this callback fires
    // immediately (no polling delay) and aborts any in-progress ORT Run().
    // Optional: it is removed before the model is freed after an out-of-memory
    // error (below), since it holds a reference into that model.
    std::optional<std::stop_callback<std::function<void()>>> stopCallback;
    stopCallback.emplace(stopToken, std::function<void()>([&ctx]() {
        ctx.stoppable.stop();
    }));

    std::vector<SkippedImage> skipped;
    std::vector<std::string> savedPaths;   // the files written, for the contact sheet
    // The noise of this run: seeded at the start of each image's base pass and
    // again at its hires pass, so nothing of a run before is in it.
    NoiseRng noise;

    std::exception_ptr denoiseException;
    bool cardFull = false;   // the run failed for lack of GPU memory
    // The images the run is through with, written or skipped. All of them: a
    // stop asked since then (during the last decode) came too late to stop
    // anything, and the run ends as one that was not stopped.
    int  through = 0;
    const auto stoppedShort = [&] { return stopToken.stop_requested() && through < num_images; };
    try {
        for (int i = 0; i < num_images; ++i) {
            if (hooks.cancelled()) break;

            hooks.startImage(i + 1);
            // Resolve the seed concretely per image (seed+i for a fixed seed;
            // a fresh randomSeed() draw when unset) so the hires pass can derive
            // its own disjoint stream and random runs stay reproducible from the
            // logged seed. Base output is unchanged: seedRng() applied the same
            // value before, just resolved inside instead of here.
            const int64_t imgSeed = (params.seed >= 0)
                                        ? params.seed + i
                                        : randomSeed();

            // Per-image refinement list. The hires pass owns its noise stream and
            // its size (SdHires.hpp).
            std::vector<RefinementPass> refinements;
            if (memory && memory->sharpen) {
                refinements.push_back(
                    [&hires, &alphas_cumprod, &cond, &hooks, imgSeed, memory](const Latent&, GenerationContext& c,
                                                                              NoiseRng& rng) -> Latent {
                        return runHiresPassOnImage(memory->source, hires, imgSeed, alphas_cumprod, cond, c, hooks, rng);
                    });
                memory->hires = recordOfHires(params, hires, ctx.hasVaeEncoder());
            } else if (hires.on) {
                refinements.push_back(
                    [&hires, &alphas_cumprod, &cond, &hooks, imgSeed](const Latent& base, GenerationContext& c,
                                                                      NoiseRng& rng) -> Latent {
                        return runHiresPass(base, hires, imgSeed, alphas_cumprod, cond, c, hooks, rng);
                    });
            }

            const auto record = buildRecord(params, cfg, prompt, neg_prompt, imgSeed, num_steps, hires,
                                            ctx.hasVaeEncoder(), !initLatent.empty(), inpainting.on,
                                            controlSpec, added, regions, regionBase);
            // Multi-image runs write <stem>_N<ext> for every image.
            const ImageJob job{
                // An Edit has noise of its own: its source may be of this seed.
                .noiseSeed = initLatent.empty() ? imgSeed : editNoiseSeed(imgSeed, prepared->sourceMark),
                .outPath = memory ? std::string() : gallery::batchImagePath(outputPath, i + 1, num_images),
                .record  = record ? &*record : nullptr,
                .into    = memory ? &memory->result : nullptr,
                .basePass = !memory || !memory->sharpen};

            Logger::info("--- Image " + std::to_string(i + 1) + "/" + std::to_string(num_images) + " ---");
            bool produced = false;
            try {
                produced = generateOneImage(
                    ctx, cond, basePass, baseSchedule, alphas_cumprod, job, initLatent,
                    inpainting.on ? &inpainting.latentMask : nullptr,
                    refinements, postProcessors, hooks, noise, params.debug);
            } catch (const NonFiniteOutputError& e) {
                // Content-dependent failure of this image only: nothing was saved
                // for it, and the cached model holds no state of a pass, so the
                // remaining images run normally.
                Logger::error("Image " + std::to_string(i + 1) + "/" + std::to_string(num_images)
                              + " (seed " + std::to_string(imgSeed) + ") skipped: " + e.what());
                skipped.push_back({i + 1, imgSeed, e.what(),
                                   dynamic_cast<const UnetNonFiniteError*>(&e) != nullptr});
                ++through;
                continue;
            }
            if (!produced) break;  // cancelled or aborted
            if (!job.outPath.empty()) savedPaths.push_back(job.outPath);
            ++through;
        }
        // The images of a batch side by side in one more file. Never a reason
        // to fail a run whose images are saved.
        if (params.contactSheet && savedPaths.size() >= 2 && !stoppedShort()) {
            const std::string sheetPath = sheet::batchSheetPath(outputPath);
            try {
                sheet::writeSheet(savedPaths, sheetPath);
                Logger::info("Contact sheet: " + sheetPath);
            } catch (const std::exception& e) {
                Logger::error(std::string("Contact sheet not written: ") + e.what());
            }
        }
        Logger::info(stoppedShort()
                         ? "=== Pipeline cancelled after " + fmtMs(tTotal) + " ==="
                         : "=== Pipeline complete in " + fmtMs(tTotal) + " ===");
    } catch (const Ort::Exception& e) {
        if (stopToken.stop_requested()) {
            Logger::info("Generation cancelled mid-step (ORT terminated).");
            Logger::info("=== Pipeline cancelled after " + fmtMs(tTotal) + " ===");
        } else {
            // The cached model holds no state of the run or of a pass (see
            // Conditioning / PassGeometry), so the NEXT generation is clean.
            state.inferenceFailureSeen.store(true);
            // An Edit of an image in memory is a detail's redraw.
            denoiseException = describeOrtFailure(e, !memory          ? OrtDuring::Generation
                                                     : memory->sharpen ? OrtDuring::Sharpen
                                                                       : OrtDuring::Detail);
            cardFull = sd::cardIsFull(sd::classifyOrtFailure(e.what()));
        }
    }

    if (cardFull) {
        // A session keeps what it took, and the run that failed took the whole
        // card: the next one found no room, not even for the handles a new
        // thread opens, and failed at once until the app was restarted (QA pass
        // 17). So the model is dropped; the next run loads it again on an empty
        // card. `ctx` is dead from here on: nothing below reads it.
        Logger::info("Out of GPU memory: the loaded model is released, the next run loads it again.");
        stopCallback.reset();   // a Cancel now would reach a freed RunOptions
        state.models.clear();
    }

    if (denoiseException)
        std::rethrow_exception(denoiseException);

    if (!skipped.empty() && !stoppedShort())
        throwForSkipped(skipped, num_images, cfg.unetChecked);
    return through == num_images;
}

bool Pipeline::run(const RunRequest& request, const RunHooks& hooks) {
    return runPipelineImpl(*state_, request, hooks, nullptr);
}

cv::Mat runPipelineOnImage(Pipeline& pipeline,
                           const RunRequest& request,
                           const cv::Mat& source,
                           const cv::Mat& mask,
                           const RunHooks& hooks) {
    if (request.params.initImagePath.empty())
        throw std::logic_error("runPipelineOnImage: the settings must name the file the image comes from");
    MemoryImages memory{source, mask, {}};
    runPipelineImpl(pipeline.state(), request, hooks, &memory);
    return std::move(memory.result);
}

HiresOnImage runHiresOnImage(Pipeline& pipeline, const RunRequest& request, const cv::Mat& image,
                             const RunHooks& hooks) {
    if (!request.params.initImagePath.empty() || !request.params.hires.enabled)
        throw std::logic_error("runHiresOnImage: a run from the prompt with its hires pass on");
    MemoryImages memory{image, {}, {}};
    memory.sharpen = true;
    runPipelineImpl(pipeline.state(), request, hooks, &memory);
    return {std::move(memory.result), std::move(memory.hires)};
}

} // namespace sd
