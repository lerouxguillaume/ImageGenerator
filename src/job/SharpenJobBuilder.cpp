#include "SharpenJobBuilder.hpp"

#include "../lora/LoraCatalog.hpp"
#include "../sd/core/RecordParams.hpp"

#include <algorithm>
#include <utility>

namespace sharpen {

FromRecord requestFromRecord(const gallery::GenerationRecord* record, const Installed& installed,
                             std::string sourcePath, std::string outputPath) {
    const auto refused = [](std::string why) {
        FromRecord out;
        out.whyNot = std::move(why);
        return out;
    };
    if (!record || record->otherTool.enabled) return refused("This image has no settings of the app.");
    if (record->hires.enabled) return refused("Already sharpened.");
    if (record->upscale.enabled) return refused("It was upscaled: sharpen the image it was made from.");
    if (record->img2img.enabled && record->img2img.inpaint && !record->img2img.extend.any())
        return refused("Only a part of it was redrawn.");
    const auto model = std::find_if(installed.models.begin(), installed.models.end(),
                                    [&](const models::Entry& m) { return m.id == record->modelId; });
    if (model == installed.models.end())
        return refused("Its model is not installed"
                       + (record->modelName.empty() ? std::string(".") : ": " + record->modelName + "."));
    if (!model->capabilities.vaeEncoderAvailable)
        return refused("Its model has no VAE encoder: it cannot read an image.");
    if (!model->capabilities.hiresCapable || !model->capabilities.pixelHiresCapable)
        return refused("Its model has one size.");
    const imagesize::Size base{record->width, record->height};
    const auto            pass = imagesize::sharpenPass(base, model->type, installed.cardMb);
    if (!pass) return refused("It is already as large as this graphics card can sharpen.");

    FromRecord out;
    out.size = pass->size;
    sd::SharpenRequest& request = out.request;
    GenerationParams&   params  = request.params;
    sd::applyRecord(*record, params);
    for (const gallery::RecordLora& lora : record->loras) {
        const int file = lora_catalog::findByName(installed.loras, lora.file);
        if (file < 0) return refused("Its LoRA is not in the folder: " + lora.file + ".");
        params.loras.push_back({installed.loras[static_cast<std::size_t>(file)], lora.scale});
    }
    // What the image was made from has done its part: the pass starts from the
    // image itself.
    params.control   = {};
    params.extend    = {};
    params.width     = base.w;
    params.height    = base.h;
    params.numImages = 1;
    params.hires         = {};
    params.hires.enabled = true;
    params.hires.scale   = pass->scale;
    params.hires.mode    = installed.upscaler ? UpscaleMode::Upscaler : UpscaleMode::Pixel;
    if (installed.upscaler) params.hires.upscaler = *installed.upscaler;

    request.sourcePath     = std::move(sourcePath);
    request.outputPath     = std::move(outputPath);
    request.modelDir       = model->path;
    request.prompt         = record->compiledPrompt;
    request.negativePrompt = record->compiledNegative;
    return out;
}

HiresConfig duringRun(imagesize::Size size, ModelType family, long long cardMb) {
    HiresConfig hires;
    const auto  pass = imagesize::sharpenPass(size, family, cardMb);
    if (!pass) return hires;
    hires.enabled = true;
    hires.scale   = pass->scale;
    hires.mode    = UpscaleMode::Latent;
    return hires;
}

}  // namespace sharpen
