#include "GenerationJobBuilder.hpp"

#include "../gallery/ImageMetadata.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptForRun.hpp"
#include "../size/ImageSize.hpp"

#include <cstddef>
#include <exception>
#include <utility>

namespace jobbuilder {

Seed resolveSeed(bool locked, const std::string& fieldText, std::int64_t fresh) {
    std::int64_t seed = -1;
    if (locked && !fieldText.empty()) {
        try { seed = std::stoll(fieldText); }
        catch (const std::exception&) { seed = -1; }
    }
    if (seed < 0) return {fresh, true};
    return {seed, false};
}

std::vector<LoraEntry> tickedLoras(const std::vector<std::string>& available,
                                   const std::vector<bool>&        selected,
                                   const std::vector<float>&       scales,
                                   const std::vector<bool>&        shown) {
    std::vector<LoraEntry> out;
    for (std::size_t i = 0; i < available.size(); ++i) {
        if (i < selected.size() && selected[i] && (i >= shown.size() || shown[i]))
            out.push_back({available[i], i < scales.size() ? scales[i] : 1.0f});
    }
    return out;
}

namespace {

std::string sizeText(int w, int h) { return std::to_string(w) + "x" + std::to_string(h); }

} // namespace

Built build(const Request& request) {
    Built built;
    std::vector<std::string>& changed = built.changed;
    GenerationParams params = request.panel;
    const bool edit = !params.initImagePath.empty();
    const bool sizeAsked = params.width > 0 || params.height > 0;

    if (edit || !request.capabilities.hiresCapable) {
        if (sizeAsked)
            changed.push_back("size " + sizeText(params.width, params.height) + " not used: "
                              + (edit ? std::string("an Edit has the size of its source")
                                      : std::string("this model's UNet has a fixed size")));
        params.width = params.height = 0;
    } else {
        const imagesize::Size size = imagesize::effective({params.width, params.height}, request.modelType);
        if (params.width > 0 && params.height > 0 && (size.w != params.width || size.h != params.height))
            changed.push_back("size " + sizeText(params.width, params.height) + " run at "
                              + sizeText(size.w, size.h) + ": multiples of " + std::to_string(imagesize::kStep)
                              + ", within what the model family takes");
        params.width  = size.w;
        params.height = size.h;
    }

    params.control             = request.control;
    params.control.detectorDir = request.detectorDir;

    // A prompt per region: the card's, or the given ones.
    params.regions    = request.regionsOn ? region::fromCard(request.regionCard) : request.givenRegions;
    params.regionBase = request.regionsOn ? 0.0f : request.givenRegionBase;

    // An extension belongs to an Edit, on a model that takes other sizes.
    if (!edit || !request.capabilities.hiresCapable || !request.capabilities.pixelHiresCapable) {
        if (params.extend.any())
            changed.push_back(!edit ? std::string("extension not used: it needs an Edit source")
                                    : std::string("extension not used: this model has a fixed size"));
        params.extend = {};
    }

    if (edit && request.maskGrey) {
        params.maskGrey = *request.maskGrey;
        params.maskW    = request.maskW;
        params.maskH    = request.maskH;
    }
    if (!edit && (!request.maskPath.empty() || request.maskGrey))
        changed.push_back("mask not used: it needs an Edit source");
    params.maskPath = edit ? request.maskPath : std::string();

    built.seed    = resolveSeed(request.seedLocked, request.seedText, request.freshSeed);
    params.seed   = built.seed.value;
    if (request.generationData)
        params.source = gallery::GenerationSource{request.typedPrompt, request.modelId, request.modelName};
    else
        params.source.reset();

    if (request.capabilities.loraCompatible || request.lorasAsGiven)
        params.loras.insert(params.loras.end(), request.loras.begin(), request.loras.end());
    else if (!request.loras.empty())
        changed.push_back("LoRAs not applied: this model cannot take LoRAs");

    // An Edit has the size of its source: no second pass on top of it (a 768 px
    // source at 1.5 went to 1152 px and out of GPU memory, QA pass 16, K4). The
    // other hires settings stay as they are, for the next run from the prompt.
    if (edit && params.hires.enabled) {
        changed.push_back("hires pass off: an Edit keeps the size of its source");
        params.hires.enabled = false;
    }

    if (params.hires.enabled && params.hires.mode != UpscaleMode::Latent
        && !request.capabilities.pixelHiresCapable) {
        changed.push_back("hires mode latent: this model's VAE encoder has a fixed size");
        params.hires.mode = UpscaleMode::Latent;
    }
    if (params.hires.enabled && params.hires.mode == UpscaleMode::Upscaler) {
        if (request.hiresUpscaler) {
            params.hires.upscaler      = *request.hiresUpscaler;
            params.hires.upscalerOnCpu = request.upscalerOnCpu;
        } else {
            changed.push_back("hires mode pixel: no upscaler installed");
            params.hires.mode = UpscaleMode::Pixel;
        }
    }

    built.job.prompt = request.givenPrompt
                         ? *request.givenPrompt
                         : prompt::compileForRun(request.typedPrompt, request.boosters, request.tokenizer,
                                                 request.modelType);
    built.job.negativePrompt = request.givenNegative ? *request.givenNegative
                                                     : PromptCompiler::compileNegative(request.typedPrompt);
    built.job.outputPath     = request.outputPath;
    built.job.params         = std::move(params);
    built.job.modelDir       = request.modelDir;
    built.job.loraCompatible = request.capabilities.loraCompatible || request.lorasAsGiven;
    return built;
}

} // namespace jobbuilder
