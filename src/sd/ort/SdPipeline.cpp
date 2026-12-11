#include "../../gallery/ImageFile.hpp"
#include "../../family/ModelFamily.hpp"
#include "../../gallery/ImageMetadata.hpp"
#include "../../gallery/OutputGallery.hpp"
#include "SdPipeline.hpp"
#include "SdPipelineImage.hpp"
#include "SdControlNet.hpp"
#include "ControlImage.hpp"
#include "SdDenoise.hpp"
#include "SdHires.hpp"
#include "SdRun.hpp"
#include "SdUtils.hpp"
#include "LoadStopped.hpp"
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

// runPipeline() is the order of a run; each step it names is a function of this
// file, or its own file for the two that are passes: SdDenoise (the denoising
// loop) and SdHires (the hires pass).

namespace sd {

namespace {

// Debug dumps (`--debug-save-latent`, `--debug-save-cond`): empty = off.
std::string g_debugLatentPath;
std::string g_debugCondPath;

// A NumPy .npy file (version 1.0): float32, little-endian, of the given shape
// (its values must multiply to the count).
void writeNpy(const std::string& path, const std::vector<float>& values, const std::vector<std::size_t>& shape) {
    std::size_t count = 1;
    std::string dims;
    for (const std::size_t d : shape) { count *= d; dims += std::to_string(d) + ", "; }
    if (values.empty() || count != values.size()) {
        Logger::error("Not saved: " + path + ": " + std::to_string(values.size()) + " values for (" + dims + ")");
        return;
    }
    std::string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + dims + "), }";
    while ((10 + header.size() + 1) % 64 != 0) header.push_back(' ');
    header.push_back('\n');
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
    const unsigned char length[2] = {static_cast<unsigned char>(header.size() & 0xff),
                                     static_cast<unsigned char>(header.size() >> 8)};
    out.write(magic, 8);
    out.write(reinterpret_cast<const char*>(length), 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(values.data()),
              static_cast<std::streamsize>(values.size() * sizeof(float)));
    if (out) Logger::info("Saved: " + path + " (" + dims + ")");
    else     Logger::error("Not saved: cannot write " + path);
}

// Offset added to a per-image seed to source the img2img base-pass noise. The
// usual source image is this app's own txt2img output, and reusing its seed
// (seed lock on) adds back the exact noise that image was denoised from: the
// noise is then correlated with the image and the UNet cannot separate the two
// (blocky / mosaic, crushed-contrast output; QA pass 4, SD 1.5 and SDXL). With
// its own stream, img2img at seed S never shares noise with txt2img at seed S.
// Distinct from kHiresSeedOffset so an img2img + hires run keeps two streams.
constexpr int64_t kImg2ImgSeedOffset = 0x85EBCA6B;  // fixed constant

// Per-image pipeline seams: the hires pass is a refinement pass, the paste-back
// of inpainting a post-processor, and neither touches the control flow in
// generateOneImage(). A refinement pass maps a latent to a latent (at a
// possibly different resolution); a post-processor maps a decoded image.
using RefinementPass     = std::function<Latent(Latent, GenerationContext&)>;
using ImagePostProcessor = std::function<cv::Mat(cv::Mat)>;


// An edit (img2img, inpainting, a redrawn part) asked of a model with no VAE
// encoder is an error, never a run from the prompt alone.
const char* const kNoVaeEncoderMessage =
    "This model cannot redraw an image: it has no VAE encoder (vae_encoder.onnx). Re-import the model.";

// ── Inputs read before anything expensive ─────────────────────────────────────

struct SourceImages {
    cv::Mat init;   // img2img source (BGR); empty = txt2img
    cv::Mat mask;   // inpainting mask (grey, white = regenerate); empty = none
    cv::Mat control;   // ControlNet's control image (BGR); empty = no ControlNet
};

// `memory`: the source and its mask are these, already read (runPipelineOnImage);
// the files the settings name are then not opened.
SourceImages readSourceImages(const GenerationParams& params, const MemoryImages* memory) {
    if (memory) {
        if (memory->source.empty())
            throw std::runtime_error("No source image given for the run on an image in memory");
        SourceImages src;
        src.init = memory->source;
        src.mask = memory->mask;
        if (params.control.enabled()) src.control = readControlImage(params.control.imagePath);
        return src;
    }
    // img2img: read the source image before anything expensive. A missing or
    // unreadable file must fail here, not after a model load that can take a
    // minute. Never fall back to txt2img: the caller asked to edit a specific
    // image and would get an unrelated one reported as success.
    SourceImages src;
    cv::Mat& initImg = src.init;
    if (!params.initImagePath.empty()) {
        initImg = cv::imread(params.initImagePath, cv::IMREAD_COLOR);
        if (initImg.empty())
            throw std::runtime_error("Could not read the source image for img2img: "
                                     + params.initImagePath);
    }

    // Inpainting: the mask is read here for the same reason. It only means
    // something with a source image.
    cv::Mat& maskImg = src.mask;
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
    if (params.control.enabled()) src.control = readControlImage(params.control.imagePath);
    return src;
}

// Outpainting: the source replaced by a larger
// canvas that holds it, and the mask by one that is white over what was added.
// From here on the run is an inpainting run on the canvas. A mask that came
// with the source is kept, at its place. The added band is given the colours
// of the image's edge spread outward: it is what "the image" is there, for a
// run whose painted area starts from the image.
// What was added; nothing when nothing was asked.
outpaint::Sides extendSources(SourceImages& src, const GenerationParams& params, const ModelConfig& cfg) {
    if (!params.extend.any()) return {};
    if (src.init.empty())
        throw std::runtime_error("An extension of the image was asked without a source image");

    const outpaint::Plan plan = outpaint::plan(src.init.cols, src.init.rows, params.extend, cfg.type);
    const auto sizeText = [](imagesize::Size s) { return std::to_string(s.w) + "x" + std::to_string(s.h); };
    if (!plan.added.any())
        throw std::runtime_error("The image cannot be extended: at " + sizeText(plan.base)
                                 + " it is already as large as this model family takes");
    const imagesize::Size own{cfg.image_w, cfg.image_h};
    if (plan.canvas != own && !(cfg.hiresCapable && cfg.pixelHiresCapable))
        throw std::runtime_error("The image cannot be extended to " + sizeText(plan.canvas)
                                 + ": this model's " + (cfg.hiresCapable ? "VAE encoder" : "UNet")
                                 + " has a fixed size (" + sizeText(own)
                                 + "). Re-import the model to use other sizes.");

    const outpaint::Sides& a = plan.added;
    Logger::info("Outpainting: " + sizeText(plan.base) + " extended to " + sizeText(plan.canvas)
                 + " (left " + std::to_string(a.left) + ", top " + std::to_string(a.top)
                 + ", right " + std::to_string(a.right) + ", bottom " + std::to_string(a.bottom) + ")"
                 + (plan.differsFrom(params.extend)
                        ? ", less or other than asked: multiples of " + std::to_string(imagesize::kStep)
                          + ", within what the model family takes"
                        : ""));

    const cv::Rect place(plan.x, plan.y, plan.base.w, plan.base.h);
    cv::Mat base;
    cv::resize(src.init, base, {plan.base.w, plan.base.h}, 0, 0,
               plan.base.w < src.init.cols ? cv::INTER_AREA : cv::INTER_LINEAR);
    cv::Mat canvas(plan.canvas.h, plan.canvas.w, base.type(), cv::Scalar::all(128));
    base.copyTo(canvas(place));

    cv::Mat band(plan.canvas.h, plan.canvas.w, CV_8UC1, cv::Scalar(255));
    band(place).setTo(0);
    inpaint::fillFromSurroundings(canvas.data, inpaint::fromGrey(band.data, plan.canvas.w, plan.canvas.h),
                                  plan.canvas.w, plan.canvas.h, canvas.channels());

    cv::Mat mask = band;
    if (!src.mask.empty()) {
        cv::Mat painted;
        cv::resize(src.mask, painted, {plan.base.w, plan.base.h}, 0, 0, cv::INTER_LINEAR);
        painted.copyTo(mask(place));
    }
    src.init = canvas;
    src.mask = mask;
    return plan.added;
}

// The size of the run (imagesize::runSize, which the settings panel shows):
// the one asked for, or for an Edit with none asked the source's own, as the
// family can run it; the model's own when nothing is asked, and when the model
// cannot run another one (a UNet, or for an Edit a VAE encoder, exported at a
// fixed size). `extended`: the source is an outpainting canvas, which decides
// the size; one asked for is not followed.
void applyRequestedSize(ModelConfig& cfg, const GenerationParams& params, const cv::Mat& init,
                        bool extended) {
    const imagesize::Size own{cfg.image_w, cfg.image_h};
    if (extended && (params.width > 0 || params.height > 0))
        Logger::warn("Size " + std::to_string(params.width) + "x" + std::to_string(params.height)
                     + " not followed: the extended image decides the size");
    imagesize::SizeInput in;
    in.family  = cfg.type;
    in.own     = own;
    in.capable = {cfg.hiresCapable, cfg.pixelHiresCapable, cfg.vaeEncoderAvailable};
    in.asked   = extended ? imagesize::Size{} : imagesize::Size{params.width, params.height};
    in.edit    = !init.empty();
    in.source  = {init.cols, init.rows};
    const imagesize::RunSize run = imagesize::runSize(in);
    const imagesize::Size want = run.wanted;
    if (want == own) return;

    const bool asked = run.from == imagesize::RunSize::From::Asked;
    const std::string wanted = std::to_string(want.w) + "x" + std::to_string(want.h);
    const std::string mine   = std::to_string(own.w) + "x" + std::to_string(own.h);
    if (run.fixedByModel) {
        // An Edit that asked for nothing is not a mistake of the user's: said
        // without the warning mark.
        const std::string msg = "Size " + wanted + " not run: this model's "
                              + (cfg.hiresCapable ? "VAE encoder" : "UNet") + " has a fixed size, using "
                              + mine + ". Re-import the model to use other sizes.";
        if (asked) Logger::warn(msg); else Logger::info(msg);
        return;
    }
    if (asked && (want.w != params.width || want.h != params.height)
        && params.width > 0 && params.height > 0)
        Logger::info("Size " + std::to_string(params.width) + "x" + std::to_string(params.height)
                     + " asked: run at " + wanted + " (multiples of "
                     + std::to_string(imagesize::kStep) + ", within what the model family takes)");
    else
        Logger::info(std::string("Size: ") + wanted + (asked ? "" : " (that of the source image)"));
    cfg.image_w = want.w;
    cfg.image_h = want.h;
}

// ── Text ─────────────────────────────────────────────────────────────────────

// Both prompts encoded into `cond`.
void encodePrompts(const std::string& prompt, const std::string& neg_prompt,
                   const std::vector<std::string>& regionTexts,
                   const ModelConfig& cfg, GenerationContext& ctx, Conditioning& cond) {
    // Read once for the process (resourceDir(), not the working folder).
    const ClipTokenizer& tokenizer = clipTokenizer();
    // Both prompts cut into chunks of 77 tokens, the same number for the two.
    // The texts of the regions too: every text of the run has one shape.
    const PromptPlans plans = planPrompts(tokenizer, prompt, neg_prompt, ctx, regionTexts);
    cond.regions.assign(regionTexts.size(), {});
    if (cfg.type == ModelType::SDXL) {
        cond.text_embed   = encodeTextSDXL(plans.positive, prompt,     ctx, cond.embed_shape, cond.text_embeds_pool);
        cond.uncond_embed = encodeTextSDXL(plans.negative, neg_prompt, ctx, cond.embed_shape, cond.uncond_embeds_pool);
        for (std::size_t i = 0; i < regionTexts.size(); ++i)
            cond.regions[i].embed = encodeTextSDXL(plans.regions[i], regionTexts[i], ctx, cond.embed_shape,
                                                   cond.regions[i].pool);
    } else {
        cond.text_embed   = encodeText(plans.positive, prompt,     ctx, cond.embed_shape);
        cond.uncond_embed = encodeText(plans.negative, neg_prompt, ctx, cond.embed_shape);
        for (std::size_t i = 0; i < regionTexts.size(); ++i)
            cond.regions[i].embed = encodeText(plans.regions[i], regionTexts[i], ctx, cond.embed_shape);
    }
}

// The encoded text of a run, kept with the loaded model and taken back by a
// run with the same two prompts (TextReuse.hpp). Copies: a few MB at most.
void keepText(KeptText& kept, const std::string& prompt, const std::string& neg_prompt,
              const std::vector<std::string>& regionTexts, const Conditioning& cond) {
    kept.valid              = false;   // stays so if a copy throws
    kept.prompt             = prompt;
    kept.negative           = neg_prompt;
    kept.regionTexts        = regionTexts;
    kept.regions            = cond.regions;
    kept.text_embed         = cond.text_embed;
    kept.uncond_embed       = cond.uncond_embed;
    kept.embed_shape        = cond.embed_shape;
    kept.text_embeds_pool   = cond.text_embeds_pool;
    kept.uncond_embeds_pool = cond.uncond_embeds_pool;
    kept.valid              = true;
}

void takeKeptText(const KeptText& kept, Conditioning& cond) {
    cond.text_embed         = kept.text_embed;
    cond.uncond_embed       = kept.uncond_embed;
    cond.embed_shape        = kept.embed_shape;
    cond.text_embeds_pool   = kept.text_embeds_pool;
    cond.uncond_embeds_pool = kept.uncond_embeds_pool;
    cond.regions            = kept.regions;
}

void logEmbeddingStats(const Conditioning& cond) {
    // RMS norm and cosine similarity between cond/uncond embeddings.
    // Near-identical embeddings (sim > 0.99) mean CFG has no effect.
    auto rms = [](const std::vector<float>& v) {
        float s = 0.0f;
        for (float x : v) s += x * x;
        return std::sqrt(s / static_cast<float>(v.size()));
    };
    float dot = 0.0f, na = 0.0f, nb = 0.0f;
    for (size_t i = 0; i < cond.text_embed.size(); ++i) {
        dot += cond.text_embed[i] * cond.uncond_embed[i];
        na  += cond.text_embed[i] * cond.text_embed[i];
        nb  += cond.uncond_embed[i] * cond.uncond_embed[i];
    }
    const float sim = (na > 0.0f && nb > 0.0f) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0f;
    Logger::info("Embeddings: cond_rms=" + std::to_string(rms(cond.text_embed))
                 + "  uncond_rms=" + std::to_string(rms(cond.uncond_embed))
                 + "  cosine_sim=" + std::to_string(sim));
    if (!g_debugCondPath.empty()) {
        // What the UNet is given for the text: the prompt's and the negative's
        // embeddings, and on SDXL their pooled outputs.
        const std::vector<std::size_t> shape(cond.embed_shape.begin(), cond.embed_shape.end());
        writeNpy(g_debugCondPath + ".cond.npy", cond.text_embed, shape);
        writeNpy(g_debugCondPath + ".uncond.npy", cond.uncond_embed, shape);
        if (!cond.text_embeds_pool.empty()) {
            writeNpy(g_debugCondPath + ".pool.npy", cond.text_embeds_pool, {1, cond.text_embeds_pool.size()});
            writeNpy(g_debugCondPath + ".unpool.npy", cond.uncond_embeds_pool, {1, cond.uncond_embeds_pool.size()});
        }
    }
    if (sim > 0.99f) {
        Logger::warn("cond/uncond embeddings nearly identical"
                     " — CFG will have minimal effect; check prompt and negative prompt");
        // Log first few values at BOS (pos 0) and first content token (pos 1)
        // to determine whether the issue is in input_ids or the ONNX model.
        // embed shape: [1, 77, dim]
        if (!cond.text_embed.empty() && !cond.uncond_embed.empty()) {
            const int dim = static_cast<int>(cond.embed_shape.size() >= 3 ? cond.embed_shape[2] : 768);
            std::string cond_p0, uncond_p0, cond_p1, uncond_p1;
            for (int d = 0; d < std::min(dim, 4); ++d) {
                cond_p0   += std::to_string(cond.text_embed[d])   + " ";
                uncond_p0 += std::to_string(cond.uncond_embed[d]) + " ";
                if (dim + d < (int)cond.text_embed.size()) {
                    cond_p1   += std::to_string(cond.text_embed[dim + d])   + " ";
                    uncond_p1 += std::to_string(cond.uncond_embed[dim + d]) + " ";
                }
            }
            Logger::info("  embed[pos=0]: cond=[" + cond_p0 + "]  uncond=[" + uncond_p0 + "]");
            Logger::info("  embed[pos=1]: cond=[" + cond_p1 + "]  uncond=[" + uncond_p1 + "]");
        }
    }
}

// ── Inpainting ───────────────────────────────

struct InpaintSetup {
    bool               on = false;
    std::vector<float> latentMask;   // 1 = regenerate, per latent cell
    ImagePostProcessor pasteBack;    // lays the result over the source through the mask
    // With a fill: the source at the size of the run with the painted area
    // filled (from around it, with a colour, with noise), to encode in place of
    // the source. Else empty.
    cv::Mat            filledSource;
};

// The mask at the size of the image, with its soft edge, and at the size of
// the latents. The source at the size of the image is kept for the end: the
// generated image is laid over it through the mask, so what is outside the
// mask is the source's own pixels, not a trip through the VAE.
// `canEdit`: the run has a source image and a VAE encoder for it. Called before
// the source is encoded: with a fill, what is encoded is the filled copy.
InpaintSetup prepareInpainting(const cv::Mat& maskImg, const cv::Mat& initImg,
                               bool canEdit, int imageW, int imageH, MaskFill fill,
                               std::uint32_t fillColour, int askedFeather) {
    InpaintSetup setup;
    if (!maskImg.empty() && canEdit) {
        cv::Mat maskResized;
        cv::resize(maskImg, maskResized, {imageW, imageH}, 0, 0, cv::INTER_LINEAR);
        if (!maskResized.isContinuous()) maskResized = maskResized.clone();
        const auto painted = inpaint::fromGrey(maskResized.data, imageW, imageH);
        if (inpaint::isEmpty(painted)) {
            Logger::info("Inpainting: the mask is empty, the whole image is edited (plain img2img).");
        } else {
            const int radius = inpaint::featherRadiusFor(imageW, imageH, askedFeather);
            auto feathered = std::make_shared<std::vector<float>>(
                inpaint::feather(painted, imageW, imageH, radius));
            setup.latentMask = inpaint::toLatent(*feathered, imageW, imageH);
            setup.on = true;

            auto sourcePx = std::make_shared<cv::Mat>();
            cv::resize(initImg, *sourcePx, {imageW, imageH}, 0, 0, cv::INTER_LINEAR);
            if (!sourcePx->isContinuous()) *sourcePx = sourcePx->clone();
            if (fill != MaskFill::Original) {
                setup.filledSource = sourcePx->clone();
                std::uint8_t* px = setup.filledSource.data;
                const int     ch = setup.filledSource.channels();
                if (fill == MaskFill::Surroundings) {
                    inpaint::fillFromSurroundings(px, painted, imageW, imageH, ch);
                    Logger::info("Inpainting: the painted area starts from the colours around it");
                } else if (fill == MaskFill::Colour) {
                    inpaint::fillWithColour(px, painted, imageW, imageH, ch, fillColour);
                    Logger::info("Inpainting: the painted area starts from the colour #"
                                 + inpaint::hexOfColour(fillColour));
                } else {
                    inpaint::fillWithNoise(px, painted, imageW, imageH, ch);
                    Logger::info("Inpainting: the painted area starts from noise");
                }
            }
            const int imgW = imageW, imgH = imageH;
            setup.pasteBack = [feathered, sourcePx, imgW, imgH](cv::Mat img) {
                // Only the image of the base pass has the size of the mask.
                if (img.cols != imgW || img.rows != imgH || img.type() != sourcePx->type()) return img;
                if (!img.isContinuous()) img = img.clone();
                inpaint::pasteBack(img.data, sourcePx->data, *feathered, imgW, imgH, img.channels());
                return img;
            };

            const auto painted1 = static_cast<double>(std::count(painted.begin(), painted.end(), 1.0f));
            const auto cells    = static_cast<double>(std::count_if(setup.latentMask.begin(), setup.latentMask.end(),
                                                                    [](float m) { return m > 0.0f; }));
            Logger::info("Inpainting: " + std::to_string(std::lround(100.0 * painted1 / static_cast<double>(painted.size())))
                         + " % of the image painted, soft edge " + std::to_string(radius) + " px, "
                         + std::to_string(std::lround(100.0 * cells / static_cast<double>(setup.latentMask.size())))
                         + " % of the latent cells regenerated (those of the soft edge in part)");
        }
    }
    return setup;
}

// ── Generation data of one image ──────────────────────────────────────────────

// With the values this run uses. No source from the caller: no data (see
// GenerationParams::source).
std::optional<gallery::GenerationRecord> buildRecord(const GenerationParams& params,
                                                     const ModelConfig&      cfg,
                                                     const std::string&      prompt,
                                                     const std::string&      neg_prompt,
                                                     int64_t                 imgSeed,
                                                     int                     num_steps,
                                                     const HiresPlan&        hires,
                                                     bool                    vaeEncoderAvailable,
                                                     bool                    img2imgOn,
                                                     bool                    inpaintOn,
                                                     const controlnet::ImageSpec& controlSpec,
                                                     const outpaint::Sides&  added,
                                                     const std::vector<region::Region>& regions,
                                                     float                   regionBase) {
    if (!params.source) return std::nullopt;
    std::optional<gallery::GenerationRecord> record;
    {
        record.emplace();
        record->prompt           = params.source->prompt;
        record->modelId          = params.source->modelId;
        record->modelName        = params.source->modelName;
        record->modelType        = modelfamily::of(cfg.type).id;
        record->compiledPrompt   = prompt;
        record->compiledNegative = neg_prompt;
        record->seed             = imgSeed;
        record->steps            = num_steps;
        record->sampler          = samplerId(params.sampler);
        record->schedule         = scheduleId(params.schedule);
        record->cfg              = params.guidanceScale;
        record->negativeCfg      = params.negativeGuidanceScale;
        record->cfgRescale       = params.cfgRescale;
        record->width            = cfg.image_w;
        record->height           = cfg.image_h;
        record->regions          = regions;
        record->regionBase       = regionBase;
        for (const auto& lora : params.loras)
            record->loras.push_back(
                {std::filesystem::path(lora.path).filename().string(), lora.scale});
        if (hires.on) {
            record->hires = {true, hiresModeName(params.hires.mode, vaeEncoderAvailable),
                             hires.scale, params.hires.strength, params.hires.steps,
                             hires.latentW * 8, hires.latentH * 8, {}, {}};
            if (record->hires.mode == "upscaler") {
                record->hires.upscaler     = params.hires.upscaler.id;
                record->hires.upscalerName = params.hires.upscaler.name;
            }
        }
        if (img2imgOn)
            record->img2img = {true,
                               std::filesystem::path(params.initImagePath).filename().string(),
                               std::max(0.0f, std::min(params.strength, 1.0f)),
                               inpaintOn,
                               inpaintOn ? std::string(inpaint::maskFillId(params.maskFill)) : std::string(),
                               inpaintOn && params.maskFeather >= 0
                                   ? std::min(params.maskFeather, inpaint::kMaxFeather) : -1,
                               inpaintOn && params.maskFill == MaskFill::Colour
                                   ? inpaint::hexOfColour(params.maskFillColour) : std::string(),
                               // A mask painted in the window has no file.
                               inpaintOn ? std::filesystem::path(params.maskPath).filename().string()
                                         : std::string(),
                               added};
    }
    if (params.control.enabled()) {
        const std::filesystem::path dir(params.control.modelDir);
        // A folder given with a separator at its end has no last part.
        const std::string id = dir.has_filename() ? dir.filename().string()
                                                  : dir.parent_path().filename().string();
        record->control = {true, id,
                           params.control.modelName.empty() ? id : params.control.modelName,
                           std::filesystem::path(params.control.imagePath).filename().string(),
                           controlSpec,
                           std::clamp(params.control.strength, 0.0f, 2.0f)};
    }
    return record;
}

// ── Saving ───────────────────────────────────────────────────────────────────

void saveImage(const cv::Mat& img, const std::string& outPath,
               const gallery::GenerationRecord* record) {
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
                Logger::warn("Generation data not written: unexpected PNG layout: " + normPath);
        } catch (const std::exception& e) {
            Logger::warn("Generation data not written (" + std::string(e.what()) + "): " + normPath);
        }
    }
    gallery::writeImageFile(normPath, encBuf.data(), encBuf.size());
    Logger::info("Image saved: " + normPath);
}

// ── Failures ─────────────────────────────────────────────────────────────────

// An ONNX Runtime failure that is not a cancel, as the error the caller gets:
// out of GPU memory and a static VAE encoder are named, anything else is passed
// on as it is. Call it from the catch block (it may return the current exception).
// ONNX Runtime's wordings for a card that is full.
static bool saysOutOfMemory(const std::string& msg) {
    return msg.find("Failed to allocate") != std::string::npos
        || msg.find("out of memory")      != std::string::npos
        || msg.find("CUDA failure 2")     != std::string::npos
        || msg.find("ALLOC_FAILED")       != std::string::npos;
}
// cuBLAS / cuDNN could not start: no memory left for their handles.
static bool saysCannotStart(const std::string& msg) {
    return msg.find("STATUS_NOT_INITIALIZED") != std::string::npos;
}

std::exception_ptr describeOrtFailure(const Ort::Exception& e) {
    const std::string msg = e.what();
    const bool oom = saysOutOfMemory(msg);
    // Pixel-mode hires re-encodes the upscaled image; a static-shape VAE
    // encoder rejects it with an input-shape error on the "image" input.
    // Name the cause instead of surfacing a raw ORT message (mirrors OOM).
    const bool staticEncoder = msg.find("invalid dimensions for input: image")
                               != std::string::npos;
    if (oom) {
        // No retry / auto-step-down in v1 — fail cleanly and name the cause.
        Logger::error("Out of GPU memory during inference: " + msg);
        return std::make_exception_ptr(std::runtime_error(
            "Out of GPU memory. If hires fix is on, lower the hires scale or turn "
            "it off; otherwise reduce the image size or image count."));
    } else if (staticEncoder) {
        Logger::error("Pixel-mode hires: static-shape VAE encoder rejected the "
                      "upscaled image: " + msg);
        return std::make_exception_ptr(std::runtime_error(
            "Pixel-mode hires needs a dynamic-shape VAE encoder, but this model's "
            "encoder is static. Re-import the model to enable pixel hires, or switch "
            "the hires upscale mode to latent."));
    } else if (saysCannotStart(msg)) {
        // Seen on every run that followed an out-of-memory error, until the app
        // was restarted (QA pass 17): the sessions kept the whole card. They
        // are now dropped after such an error (runPipelineImpl), so this should
        // only show when another program holds the card. The raw text names
        // files and the machine.
        Logger::error("The GPU libraries could not start (the card is full): " + msg);
        return std::make_exception_ptr(std::runtime_error(
            "The graphics card is full and the run could not start. Close the app "
            "and start it again; if it comes back, close other programs that use "
            "the card."));
    } else {
        Logger::error("ORT exception during inference (not a cancellation).");
        return std::current_exception();
    }
}

// Images skipped because their own output was non-finite (see
// NonFiniteOutputError). Reported once the rest of the batch has run.
struct SkippedImage { int index; int64_t seed; std::string reason; bool unet; };

// Skipped images still make the run a failure for the caller (error banner,
// non-zero headless exit) — after the rest of the batch was generated.
[[noreturn]] void throwForSkipped(const std::vector<SkippedImage>& skipped,
                                  int num_images, bool unetChecked) {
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

// ── Per-image generation ──────────────────────────────────────────────────────
// One image of a batch, as an explicit pass sequence:
//   seed → base denoise pass → refinement passes → decode → post-processors → save
// Returns false when the run was cancelled/aborted (caller breaks the batch).
// Ort::Exception is NOT caught here — it propagates to runPipeline's handler so
// cancellation via SetTerminate() is classified there exactly as before.
struct ImageJob {
    int64_t                          seed = 0;
    std::string                      outPath;
    const gallery::GenerationRecord* record = nullptr;   // null = no generation data
    cv::Mat*                         into = nullptr;     // set: the image goes here and no file is written
};

void setDebugLatentPath(std::string path) { g_debugLatentPath = std::move(path); }
void setDebugCondPath(std::string path)   { g_debugCondPath = std::move(path); }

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
                             const RunHooks&            hooks) {
    // Seed immediately before the base pass. Nothing between here and the first
    // randNormal() draw inside denoiseLatent consumes the RNG. txt2img
    // draws from the image's seed itself; img2img (an init latent is present)
    // draws from its own offset stream, see kImg2ImgSeedOffset.
    seedRng(initLatent.empty() ? job.seed : job.seed + kImg2ImgSeedOffset);

    // ── base pass ──
    hooks.setStage(GenerationStage::Denoising);
    Latent latent = denoiseLatent(baseSchedule, alphas_cumprod, cond, basePass, ctx,
                                  hooks, initLatent, keepMask);
    if (latent.empty()) return false;             // cancelled/aborted inside denoising
    if (hooks.cancelled()) return false;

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

    // ── refinement passes ──
    for (const auto& pass : refinements) {
        latent = pass(std::move(latent), ctx);
        if (latent.empty() || hooks.cancelled()) return false;
    }

    if (!g_debugLatentPath.empty() && latent.w > 0 && latent.h > 0)
        writeNpy(g_debugLatentPath, latent.data,
                 {1, latent.data.size() / (static_cast<std::size_t>(latent.w) * static_cast<std::size_t>(latent.h)),
                  static_cast<std::size_t>(latent.h), static_cast<std::size_t>(latent.w)});

    // ── decode ──
    hooks.setStage(GenerationStage::DecodingImage);
    cv::Mat img = decodeLatent(latent, ctx, /*endOfImage=*/true);

    // ── image post-processors ──
    for (const auto& pp : postProcessors) img = pp(std::move(img));

    // ── save ──
    if (job.into) *job.into = std::move(img);
    else          saveImage(img, job.outPath, job.record);
    return true;
}

// ── Main pipeline ─────────────────────────────────────────────────────────────

// The run itself. `memory` null: the run of runPipeline(), its images saved
// from `outputPath`. Set: the run of runPipelineOnImage(), one image, handed
// back in memory->result and not saved.
static void runPipelineImpl(const std::string& prompt,
                            const std::string& neg_prompt,
                            const std::string& outputPath,
                            const GenerationParams& params,
                            const std::string& modelDir,
                            const RunHooks&     hooks,
                            MemoryImages*       memory) {
    std::lock_guard pipelineLock(pipelineMutex());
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

    SourceImages sources = readSourceImages(params, memory);

    // A folder that is not there must be named as such: loadModelConfig() would
    // log "No model.json found - assuming SD 1.5" and the run would then fail on
    // a missing text_encoder.onnx.
    {
        std::error_code ec;
        if (!std::filesystem::is_directory(modelDir, ec))
            throw std::runtime_error("Model folder not found: " + modelDir);
    }

    ModelConfig cfg = loadModelConfig(modelDir);
    // An edit on a model that cannot encode an image: said before the load,
    // which can take a minute (the same test as the loader's).
    if (!sources.init.empty()
        && (!cfg.vaeEncoderAvailable
            || !std::filesystem::exists(std::filesystem::path(modelDir) / "vae_encoder.onnx")))
        throw std::runtime_error(kNoVaeEncoderMessage);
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
    // Clamp: presets / headless flags can carry 0 or negative values that the UI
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
    // model is loaded. Not for a run on an image in memory (the detailer
    // redraws one face with the image's prompt).
    // The numbers as the generation data keeps them: the image is then made
    // again from its data exactly.
    std::vector<region::Region> regions;
    if (!memory)
        for (const region::Region& r : params.regions) regions.push_back(region::rounded(r));
    const float regionBase = regions.empty() ? 0.0f : region::rounded(params.regionBase);
    region::check(regions, regionBase);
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
    controlnet::ImageSpec controlSpec = params.control.image;
    cv::Mat controlImage;
    if (controlRuns) {
        const std::string detectorDir = params.control.detectorDir.empty()
            ? (resourceDir() / "detectors").string() : params.control.detectorDir;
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
    if (stoppedBefore("the model load")) return;

    hooks.setStage(GenerationStage::LoadingModel);
    // The load checks the stop between its sessions (LoadStopped.hpp).
    GenerationContext* loaded = nullptr;
    try {
        loaded = &modelManager().get(modelCfg, modelDir, params.loras, stopToken);
    } catch (const LoadStopped&) {
        Logger::info("=== Pipeline cancelled during the model load after " + fmtMs(tTotal) + " ===");
        return;
    }
    GenerationContext& ctx = *loaded;
    if (stoppedBefore("the text")) return;
    // What this run conditions the UNet with, and the size of its base pass.
    // Both are local to the run: `ctx` is the cached model and keeps none of it.
    Conditioning cond;
    cond.guidance_scale     = params.guidanceScale;
    cond.neg_guidance_scale = (params.negativeGuidanceScale > 0.0f)
                                ? params.negativeGuidanceScale
                                : params.guidanceScale;  // 0 → same as guidance_scale (standard CFG)
    cond.cfg_rescale        = params.cfgRescale;
    PassGeometry basePass{cfg.image_w / 8, cfg.image_h / 8, {}, {}, {}};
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
            reloadTextEncoders(ctx, cfg, modelDir, params.loras, stopToken);
        } catch (const LoadStopped&) {
            Logger::info("=== Pipeline cancelled while the text encoders loaded, after " + fmtMs(tTotal) + " ===");
            return;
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
    logEmbeddingStats(cond);
    if (textStep.release) releaseTextEncoders(ctx);
    if (stoppedBefore("the ControlNet")) return;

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
    if (stoppedBefore("the source image")) return;

    auto alphas_cumprod = buildAlphasCumprod(cfg.T, cfg.beta_start, cfg.beta_end);
    DenoiseSchedule baseSchedule{buildSchedule(params.schedule, alphas_cumprod, num_steps), num_steps, 0,
                                 params.sampler};
    Logger::info("Sampler: " + samplerLabel(params.sampler, params.schedule));
    Logger::info("Schedule: sigma_max=" + std::to_string(baseSchedule.sigmas[0])
                 + "  sigma_min=" + std::to_string(baseSchedule.sigmas[num_steps - 1])
                 + "  steps=" + std::to_string(num_steps));

    // Inpainting: the mask, and with a fill the source to encode in its place.
    // Post-processors of the decoded image (inpainting adds one).
    std::vector<ImagePostProcessor> postProcessors;
    const InpaintSetup inpainting = prepareInpainting(
        sources.mask, sources.init, !params.initImagePath.empty() && ctx.vaeEncoderAvailable,
        cfg.image_w, cfg.image_h, params.maskFill, params.maskFillColour,
        // An extension with no soft edge asked: its own, wider than a painted area's.
        added.any() && params.maskFeather < 0 ? outpaint::featherRadius(cfg.image_w, cfg.image_h)
                                              : params.maskFeather);
    if (inpainting.on) postProcessors.push_back(inpainting.pasteBack);

    // img2img: encode the input image once before the per-image loop.
    // sample=false (posterior mean) is deterministic, so the latent is identical
    // across all N images — no need to re-encode per iteration.
    Latent initLatent;
    if (!params.initImagePath.empty()) {
        if (!ctx.vaeEncoderAvailable) {
            // Never an image made from the prompt alone in the place of the
            // edit that was asked for (and, for a redrawn part, pasted into it).
            throw std::runtime_error(kNoVaeEncoderMessage);
        } else {
            hooks.setStage(GenerationStage::EncodingImage);
            const float clampedStrength = std::max(0.0f, std::min(params.strength, 1.0f));
            const int startStep = params.baseStartStep();   // the bar counts with the same rule
            baseSchedule.startStep = startStep;
            initLatent = encodeImage(inpainting.filledSource.empty() ? sources.init : inpainting.filledSource,
                                     cfg.image_w, cfg.image_h, ctx, /*sample=*/false);
            Logger::info("img2img: strength=" + std::to_string(clampedStrength)
                         + "  startStep=" + std::to_string(startStep)
                         + "/" + std::to_string(num_steps));
        }
    }

    if (stoppedBefore("the denoising")) return;

    // When request_stop() is called on the owning jthread, this callback fires
    // immediately (no polling delay) and aborts any in-progress ORT Run().
    // Optional: it is removed before the model is freed after an out-of-memory
    // error (below), since it holds a reference into that model.
    std::optional<std::stop_callback<std::function<void()>>> stopCallback;
    stopCallback.emplace(stopToken, std::function<void()>([&ctx]() {
        ctx.run_opts.SetTerminate();
    }));

    // Constant across the batch: whether the hires pass runs, its size and schedule.
    const HiresPlan hires = planHires(params, cfg, ctx, inpainting.on, alphas_cumprod);

    std::vector<SkippedImage> skipped;
    std::vector<std::string> savedPaths;   // the files written, for the contact sheet

    std::exception_ptr denoiseException;
    bool cardFull = false;   // the run failed for lack of GPU memory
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
            if (hires.on) {
                refinements.push_back(
                    [&hires, &alphas_cumprod, &cond, &hooks, imgSeed](const Latent& base, GenerationContext& c) -> Latent {
                        return runHiresPass(base, hires, imgSeed, alphas_cumprod, cond, c, hooks);
                    });
            }

            const auto record = buildRecord(params, cfg, prompt, neg_prompt, imgSeed, num_steps, hires,
                                            ctx.vaeEncoderAvailable, !initLatent.empty(), inpainting.on,
                                            controlSpec, added, regions, regionBase);
            // Multi-image runs write <stem>_N<ext> for every image.
            const ImageJob job{imgSeed,
                               memory ? std::string() : gallery::batchImagePath(outputPath, i + 1, num_images),
                               record ? &*record : nullptr,
                               memory ? &memory->result : nullptr};

            Logger::info("--- Image " + std::to_string(i + 1) + "/" + std::to_string(num_images) + " ---");
            bool produced = false;
            try {
                produced = generateOneImage(
                    ctx, cond, basePass, baseSchedule, alphas_cumprod, job, initLatent,
                    inpainting.on ? &inpainting.latentMask : nullptr,
                    refinements, postProcessors, hooks);
            } catch (const NonFiniteOutputError& e) {
                // Content-dependent failure of this image only: nothing was saved
                // for it, and the cached model holds no state of a pass, so the
                // remaining images run normally.
                Logger::error("Image " + std::to_string(i + 1) + "/" + std::to_string(num_images)
                              + " (seed " + std::to_string(imgSeed) + ") skipped: " + e.what());
                skipped.push_back({i + 1, imgSeed, e.what(),
                                   dynamic_cast<const UnetNonFiniteError*>(&e) != nullptr});
                continue;
            }
            if (!produced) break;  // cancelled or aborted
            if (!job.outPath.empty()) savedPaths.push_back(job.outPath);
        }
        // The images of a batch side by side in one more file. Never a reason
        // to fail a run whose images are saved.
        if (params.contactSheet && savedPaths.size() >= 2 && !stopToken.stop_requested()) {
            const std::string sheetPath = sheet::batchSheetPath(outputPath);
            try {
                sheet::writeSheet(savedPaths, sheetPath);
                Logger::info("Contact sheet: " + sheetPath);
            } catch (const std::exception& e) {
                Logger::error(std::string("Contact sheet not written: ") + e.what());
            }
        }
        Logger::info(stopToken.stop_requested()
                         ? "=== Pipeline cancelled after " + fmtMs(tTotal) + " ==="
                         : "=== Pipeline complete in " + fmtMs(tTotal) + " ===");
    } catch (const Ort::Exception& e) {
        if (stopToken.stop_requested()) {
            Logger::info("Generation cancelled mid-step (ORT terminated).");
            Logger::info("=== Pipeline cancelled after " + fmtMs(tTotal) + " ===");
        } else {
            // The cached model holds no state of the run or of a pass (see
            // Conditioning / PassGeometry), so the NEXT generation is clean.
            s_inferenceFailureSeen.store(true);
            denoiseException = describeOrtFailure(e);
            cardFull = saysOutOfMemory(e.what()) || saysCannotStart(e.what());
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
        modelManager().clear();
    }

    if (denoiseException)
        std::rethrow_exception(denoiseException);

    if (!skipped.empty() && !stopToken.stop_requested())
        throwForSkipped(skipped, num_images, cfg.unetChecked);
}

void runPipeline(const std::string& prompt,
                 const std::string& neg_prompt,
                 const std::string& outputPath,
                 const GenerationParams& params,
                 const std::string& modelDir,
                 std::atomic<int>*             progressStep,
                 std::atomic<int>*             currentImage,
                 std::stop_token               stopToken,
                 std::atomic<GenerationStage>* stage,
                 preview::Slot*                preview) {
    runPipelineImpl(prompt, neg_prompt, outputPath, params, modelDir,
                    RunHooks{progressStep, currentImage, stage, std::move(stopToken), preview}, nullptr);
}

cv::Mat runPipelineOnImage(const std::string& prompt,
                           const std::string& neg_prompt,
                           const GenerationParams& params,
                           const std::string& modelDir,
                           const cv::Mat& source,
                           const cv::Mat& mask,
                           const RunHooks& hooks) {
    if (params.initImagePath.empty())
        throw std::runtime_error("runPipelineOnImage: the settings must name the file the image comes from");
    MemoryImages memory{source, mask, {}};
    runPipelineImpl(prompt, neg_prompt, {}, params, modelDir, hooks, &memory);
    return std::move(memory.result);
}

} // namespace sd
