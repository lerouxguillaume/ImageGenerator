#include "SdRunSources.hpp"
#include "SdControlNet.hpp"
#include "../../failure/Failure.hpp"
#include "../../inpaint/InpaintMask.hpp"
#include "../../managers/Logger.hpp"
#include "../../size/ImageSize.hpp"
#include "../../size/RunPlan.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <stdexcept>
#include <string>

namespace sd {

// A LoRA of the run whose file cannot be opened is an error said here, before
// the load, as for a source image: the run without it would be another image,
// saved as a success with that LoRA in its record (audit X5). Asked at every
// run, a merge already in the cache included: the record names the file. A
// file that opens and cannot be read as a LoRA is the injector's to refuse.
void requireLoraFiles(const std::vector<LoraEntry>& loras) {
    for (const auto& lora : loras) {
        // Opened as the injector opens it (sd::SafetensorsFile).
        std::error_code ec;
        if (!std::filesystem::is_regular_file(lora.path, ec) || !std::ifstream(lora.path, std::ios::binary))
            throw failure::Error(failure::input("Could not read the LoRA file: " + lora.path));
    }
}

// `memory`: the source and its mask are these, already read (runPipelineOnImage);
// the files the settings name are then not opened.
SourceImages readSourceImages(const GenerationParams& params, const MemoryImages* memory) {
    if (memory) {
        if (memory->source.empty())
            throw std::logic_error("No source image given for the run on an image in memory");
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
            throw failure::Error(failure::input("Could not read the source image for img2img: "
                                     + params.initImagePath));
    }

    // Inpainting: the mask is read here for the same reason. It only means
    // something with a source image.
    cv::Mat& maskImg = src.mask;
    if (!params.maskPath.empty()) {
        if (params.initImagePath.empty())
            throw failure::Error(failure::input("A mask was given without a source image: " + params.maskPath));
        maskImg = cv::imread(params.maskPath, cv::IMREAD_GRAYSCALE);
        if (maskImg.empty())
            throw failure::Error(failure::input("Could not read the mask for inpainting: " + params.maskPath));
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
        throw failure::Error(failure::input("An extension of the image was asked without a source image"));

    const outpaint::Plan plan = outpaint::plan(src.init.cols, src.init.rows, params.extend, cfg.type);
    const auto sizeText = [](imagesize::Size s) { return std::to_string(s.w) + "x" + std::to_string(s.h); };
    if (!plan.added.any())
        throw failure::Error(failure::input("The image cannot be extended: at " + sizeText(plan.base)
                                 + " it is already as large as this model family takes"));
    const imagesize::Size own{cfg.image_w, cfg.image_h};
    if (plan.canvas != own && !(cfg.hiresCapable && cfg.pixelHiresCapable))
        throw failure::Error(failure::input("The image cannot be extended to " + sizeText(plan.canvas)
                                 + ": this model's " + (cfg.hiresCapable ? "VAE encoder" : "UNet")
                                 + " has a fixed size (" + sizeText(own)
                                 + "). Re-import the model to use other sizes."));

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

} // namespace sd
