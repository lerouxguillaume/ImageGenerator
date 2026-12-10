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

Built build(const Request& request) {
    Built built;
    GenerationParams params = request.panel;
    const bool edit = !params.initImagePath.empty();

    if (edit || !request.capabilities.hiresCapable) {
        params.width = params.height = 0;
    } else {
        const imagesize::Size size = imagesize::effective({params.width, params.height}, request.modelType);
        params.width  = size.w;
        params.height = size.h;
    }

    params.control             = request.control;
    params.control.detectorDir = request.detectorDir;

    // A prompt per region: the card's, or none.
    params.regions    = request.regionsOn ? region::fromCard(request.regionCard) : std::vector<region::Region>{};
    params.regionBase = 0.0f;

    // An extension belongs to an Edit, on a model that takes other sizes.
    if (!edit || !request.capabilities.hiresCapable || !request.capabilities.pixelHiresCapable)
        params.extend = {};

    if (edit && request.maskGrey) {
        params.maskGrey = *request.maskGrey;
        params.maskW    = request.maskW;
        params.maskH    = request.maskH;
    }

    built.seed    = resolveSeed(request.seedLocked, request.seedText, request.freshSeed);
    params.seed   = built.seed.value;
    params.source = gallery::GenerationSource{request.typedPrompt, request.modelId, request.modelName};

    if (request.capabilities.loraCompatible)
        params.loras.insert(params.loras.end(), request.loras.begin(), request.loras.end());

    // An Edit has the size of its source: no second pass on top of it (a 768 px
    // source at 1.5 went to 1152 px and out of GPU memory, QA pass 16, K4). The
    // other hires settings stay as they are, for the next run from the prompt.
    if (edit) params.hires.enabled = false;

    if (params.hires.enabled && params.hires.mode != UpscaleMode::Latent
        && !request.capabilities.pixelHiresCapable) {
        params.hires.mode = UpscaleMode::Latent;
    }
    if (params.hires.enabled && params.hires.mode == UpscaleMode::Upscaler) {
        if (request.hiresUpscaler) {
            params.hires.upscaler      = *request.hiresUpscaler;
            params.hires.upscalerOnCpu = request.upscalerOnCpu;
        } else {
            params.hires.mode = UpscaleMode::Pixel;
        }
    }

    built.job.prompt = prompt::compileForRun(request.typedPrompt, request.boosters, request.tokenizer,
                                             request.modelType);
    built.job.negativePrompt = PromptCompiler::compileNegative(request.typedPrompt);
    built.job.outputPath     = request.outputPath;
    built.job.params         = std::move(params);
    built.job.modelDir       = request.modelDir;
    built.job.loraCompatible = request.capabilities.loraCompatible;
    return built;
}

} // namespace jobbuilder
