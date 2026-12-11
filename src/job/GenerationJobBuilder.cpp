#include "GenerationJobBuilder.hpp"

#include "../gallery/ImageMetadata.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptForRun.hpp"
#include "../size/ImageSize.hpp"
#include "../size/RunPlan.hpp"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdio>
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

std::string numberText(float v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%g", static_cast<double>(v));
    return buf;
}

// A value of the run kept within [lo, hi], said in `changed` when it moves.
void bound(int& v, int lo, int hi, const char* what, std::vector<std::string>& changed) {
    const int b = std::clamp(v, lo, hi);
    if (b != v) changed.push_back(std::string(what) + " " + std::to_string(v) + " run at " + std::to_string(b)
                                  + ": from " + std::to_string(lo) + " to " + std::to_string(hi));
    v = b;
}
void bound(float& v, float lo, float hi, const char* what, std::vector<std::string>& changed) {
    const float b = std::isnan(v) ? lo : std::clamp(v, lo, hi);
    if (b != v) changed.push_back(std::string(what) + " " + numberText(v) + " run at " + numberText(b)
                                  + ": from " + numberText(lo) + " to " + numberText(hi));
    v = b;
}

} // namespace

imagesize::Capable capableOf(const ModelCapabilities& c) {
    return {c.hiresCapable, c.pixelHiresCapable, c.vaeEncoderAvailable};
}

Built build(const Request& request) {
    Built built;
    std::vector<std::string>& changed = built.changed;
    GenerationParams params = request.panel;
    const bool edit = !params.initImagePath.empty();
    const bool sizeAsked = params.width > 0 || params.height > 0;
    const imagesize::Capable capable = capableOf(request.capabilities);

    // What the run asks for; the pipeline then decides the size from it and
    // the source (imagesize::runSize, which the panel shows).
    const std::optional<imagesize::Size> asked = imagesize::askedOf({params.width, params.height}, edit, capable);
    if (!asked) {
        if (sizeAsked)
            changed.push_back("size " + sizeText(params.width, params.height) + " not used: "
                              + (edit ? std::string("an Edit has the size of its source")
                                      : std::string("this model's UNet has a fixed size")));
        params.width = params.height = 0;
    } else {
        const imagesize::Size size = imagesize::effective(*asked, request.modelType);
        if (params.width > 0 && params.height > 0 && (size.w != params.width || size.h != params.height))
            changed.push_back("size " + sizeText(params.width, params.height) + " run at "
                              + sizeText(size.w, size.h) + ": multiples of " + std::to_string(imagesize::kStep)
                              + ", within what the model family takes");
        params.width  = size.w;
        params.height = size.h;
    }

    // A record's values (--from-image, Reuse) and the flags are not bounded by
    // a control: a text with "Steps: 100000" ran as asked (audit X2). The
    // window's sliders stay inside these.
    bound(params.numSteps, 1, kMaxSteps, "steps", changed);
    bound(params.guidanceScale, 0.0f, kMaxCfg, "CFG scale", changed);
    bound(params.negativeGuidanceScale, 0.0f, kMaxCfg, "negative CFG scale", changed);
    bound(params.cfgRescale, 0.0f, 1.0f, "CFG rescale", changed);
    bound(params.hires.steps, 0, kMaxSteps, "hires steps", changed);
    bound(params.hires.strength, 0.0f, 1.0f, "hires strength", changed);

    params.control             = request.control;
    params.control.detectorDir = request.detectorDir;

    // A prompt per region: the card's, or the given ones.
    params.regions    = request.regionsOn ? region::fromCard(request.regionCard) : request.givenRegions;
    params.regionBase = request.regionsOn ? 0.0f : request.givenRegionBase;

    // An extension belongs to an Edit, on a model that takes other sizes.
    if (!edit || !imagesize::canExtend(capable)) {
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
    // The rules are imagesize::hiresRun's, which the panel shows. A model that
    // cannot run hires keeps it on here: the pipeline says it is ignored.
    imagesize::HiresInput hin;
    hin.enabled = params.hires.enabled;
    hin.scale   = params.hires.scale;
    hin.mode    = params.hires.mode;
    hin.family  = request.modelType;
    hin.capable = capable;
    hin.upscalerInstalled = request.hiresUpscaler != nullptr;
    hin.edit    = edit;
    const imagesize::HiresRun hires = imagesize::hiresRun(hin);
    // An Edit asks for no second pass, on any model (as it asks for no size).
    if (edit && params.hires.enabled) {
        changed.push_back("hires pass off: an Edit keeps the size of its source");
        params.hires.enabled = false;
    }
    if (params.hires.enabled && hires.mode != params.hires.mode) {
        changed.push_back(hires.mode == UpscaleMode::Latent
                              ? "hires mode latent: this model's VAE encoder has a fixed size"
                              : "hires mode pixel: no upscaler installed");
        params.hires.mode = hires.mode;
    }
    if (params.hires.enabled && params.hires.mode == UpscaleMode::Upscaler) {
        params.hires.upscaler      = *request.hiresUpscaler;
        params.hires.upscalerOnCpu = request.upscalerOnCpu;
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
