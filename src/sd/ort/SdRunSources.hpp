#pragma once
// What a run reads and decides before its model is loaded: the LoRA files, the
// source image and its mask, an extension of the source, the size of the run;
// and the mask of an inpainting run. Only Pipeline's run uses it (SdPipeline.cpp).
#include "SdPipelineImage.hpp"
#include "../core/GenerationParams.hpp"
#include "../core/LoraEntry.hpp"
#include "../core/SdModelConfig.hpp"
#include "../../enum/enums.hpp"
#include "../../outpaint/OutpaintPlan.hpp"

#include <cstdint>
#include <functional>
#include <opencv2/core.hpp>
#include <vector>

namespace sd {

// An edit (img2img, inpainting, a redrawn part) asked of a model with no VAE
// encoder is an error, never a run from the prompt alone.
inline constexpr const char* kNoVaeEncoderMessage =
    "This model cannot redraw an image: it has no VAE encoder (vae_encoder.onnx). Re-import the model.";

// A LoRA of the run whose file cannot be opened is an error said before the
// load (the reasons are beside the function).
void requireLoraFiles(const std::vector<LoraEntry>& loras);

struct SourceImages {
    cv::Mat init;   // img2img source (BGR); empty = txt2img
    cv::Mat mask;   // inpainting mask (grey, white = regenerate); empty = none
    cv::Mat control;   // ControlNet's control image (BGR); empty = no ControlNet
};

// `memory`: the source and its mask are these, already read (runPipelineOnImage);
// the files the settings name are then not opened.
SourceImages readSourceImages(const GenerationParams& params, const MemoryImages* memory);

// Outpainting: the source replaced by a larger canvas that holds it, and the
// mask by one that is white over what was added. What was added; nothing when
// nothing was asked.
outpaint::Sides extendSources(SourceImages& src, const GenerationParams& params, const ModelConfig& cfg);

// The size of the run, written into `cfg` (imagesize::runSize). `extended`: the
// source is an outpainting canvas, which decides the size.
void applyRequestedSize(ModelConfig& cfg, const GenerationParams& params, const cv::Mat& init,
                        bool extended);

// A step on the decoded image of a run (inpainting adds one: the paste-back).
using ImagePostProcessor = std::function<cv::Mat(cv::Mat)>;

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
// the latents. `canEdit`: the run has a source image and a VAE encoder for it.
// Called before the source is encoded: with a fill, what is encoded is the
// filled copy.
InpaintSetup prepareInpainting(const cv::Mat& maskImg, const cv::Mat& initImg,
                               bool canEdit, int imageW, int imageH, MaskFill fill,
                               std::uint32_t fillColour, int askedFeather);

} // namespace sd
