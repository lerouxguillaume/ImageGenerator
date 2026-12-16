#include "ScreenRequest.hpp"

#include "../platform/ExecutablePath.hpp"
#include "../prompt/PromptCardCounts.hpp"

namespace jobbuilder {

void startFrom(Screen& screen, const edit::Session& edit) {
    if (!edit.active()) return;
    screen.panel.initImagePath = edit.source();
    screen.panel.strength      = edit.strength();
    screen.panel.extend        = edit.extend();
    screen.panel.maskFill       = edit.fill();
    screen.panel.maskFillColour = edit.fillColour();
    screen.panel.maskFeather    = edit.softEdge();
    screen.panel.width = screen.panel.height = 0;
    screen.mask = &edit.mask();
}

ControlConfig guideOf(const controlnet::CardState& guide) {
    ControlConfig out;
    if (!guide.active()) return out;
    out.modelDir  = guide.selected()->dir;
    out.modelName = guide.selected()->name;
    out.imagePath = guide.image();
    out.image     = controlnet::imageSpec(guide.settings());
    out.strength  = guide.strength();
    return out;
}

recolour::Request recolourOf(const edit::Session& edit, const std::string& outputPath) {
    recolour::Request out;
    out.sourcePath = edit.source();
    out.outputPath = outputPath;
    out.maskGrey   = edit.mask().grey();
    out.maskW      = edit.mask().width();
    out.maskH      = edit.mask().height();
    out.colour     = edit.recolour();
    out.feather    = edit.softEdge();
    return out;
}

const upscale::UpscalerInfo* hiresUpscalerOf(const Screen& screen, const AppConfig& settings,
                                             const std::vector<upscale::UpscalerInfo>& upscalers) {
    const auto& hires = screen.panel.hires;
    if (!hires.enabled || !screen.model.capabilities.hiresCapable) return nullptr;
    if (screen.route == upscale::HiresRoute::Pixel) return nullptr;
    const upscale::UpscalerInfo* upscaler = upscale::select(upscalers, settings.upscalerId);
    // The mode as the model takes it: Upscaler is Latent on a model whose VAE
    // encoder has a fixed size.
    imagesize::HiresInput in;
    in.enabled = hires.enabled;
    in.mode    = hires.mode;
    in.family  = screen.model.type;
    in.capable = capableOf(screen.model.capabilities);
    in.upscalerInstalled = upscaler != nullptr;
    return imagesize::hiresRun(in).mode == UpscaleMode::Upscaler ? upscaler : nullptr;
}

Request requestOf(const Screen& screen, const AppConfig& settings,
                  const std::vector<upscale::UpscalerInfo>& upscalers) {
    Request request;
    // The prompt as typed, for the generation data saved in the image: the
    // model's quality boosters are added by build() and belong to the model's
    // settings, not to the prompt.
    request.typedPrompt = screen.typedPrompt;
    if (const ModelDefaults* defaults = settings.modelDefaults(screen.model.id))
        request.boosters = defaults->qualityBoosters;
    request.tokenizer    = screen.tokenizer;
    request.outputPath   = screen.outputPath;
    request.modelDir     = screen.model.path;
    request.modelId      = screen.model.id;
    request.modelName    = screen.model.displayName;
    request.modelType    = screen.model.type;
    request.capabilities = screen.model.capabilities;
    request.panel        = screen.panel;
    // ControlNet: off unless the card is on with a ControlNet and an image.
    request.control      = screen.control;
    request.detectorDir  = platform::appPath(settings.detectorDir);
    // A prompt per region: the boxes, their texts as the text encoder gets
    // them.
    request.givenRegions = prompt::compiledRegions(screen.regions, screen.model.type);
    request.givenRegionBase = request.givenRegions.empty() ? 0.0f : screen.regionBase;
    // Inpainting: the mask painted on the Edit source goes with this run only.
    if (screen.mask && !screen.mask->empty()) {
        request.maskGrey = &screen.mask->grey();
        request.maskW    = screen.mask->width();
        request.maskH    = screen.mask->height();
    }
    // A switch left on over an empty field locks nothing.
    request.seedLocked = screen.seedLocked && !screen.seedText.empty();
    request.seedText   = screen.seedText;
    request.freshSeed  = screen.freshSeed;
    request.loras      = screen.loras;
    // Upscaler mode: the upscaler and where it runs.
    request.hiresUpscaler = hiresUpscalerOf(screen, settings, upscalers);
    request.upscalerOnCpu = screen.route == upscale::HiresRoute::Cpu;
    return request;
}

} // namespace jobbuilder
