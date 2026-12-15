#include "VaryJobBuilder.hpp"

#include "../lora/LoraCatalog.hpp"
#include "../sd/core/RecordParams.hpp"

#include <algorithm>
#include <utility>

namespace vary {

FromRecord requestFromRecord(const gallery::GenerationRecord* record, const std::vector<models::Entry>& models,
                             const std::vector<std::string>& loras, std::int64_t seed, std::string outputPath) {
    const auto refused = [](std::string why) { return FromRecord{std::move(why), {}}; };
    if (!record || record->otherTool.enabled) return refused("This image has no settings of the app.");
    const auto model = std::find_if(models.begin(), models.end(),
                                    [&](const models::Entry& m) { return m.id == record->modelId; });
    if (model == models.end())
        return refused("Its model is not installed"
                       + (record->modelName.empty() ? std::string(".") : ": " + record->modelName + "."));
    if (record->img2img.enabled) return refused("It was made from another image.");
    if (record->control.enabled) return refused("It was made with a guide image.");

    FromRecord out;
    jobbuilder::Request& request = out.request;
    for (const gallery::RecordLora& lora : record->loras) {
        const int file = lora_catalog::findByName(loras, lora.file);
        if (file < 0) return refused("Its LoRA is not in the folder: " + lora.file + ".");
        request.loras.push_back({loras[static_cast<std::size_t>(file)], lora.scale});
    }
    // It had them: the capability of today's list does not take them away.
    request.lorasAsGiven = true;

    // The strings the text encoders were given; the prompt as typed goes on
    // into the new image's data.
    request.typedPrompt   = record->prompt;
    request.givenPrompt   = record->compiledPrompt;
    request.givenNegative = record->compiledNegative;
    request.outputPath    = std::move(outputPath);
    request.modelDir      = model->path;
    request.modelId       = model->id;
    request.modelName     = model->displayName;
    request.modelType     = model->type;
    request.capabilities  = model->capabilities;
    sd::applyRecord(*record, request.panel);
    // Sharpened once it was made, or with an upscaler: the new one is not, and
    // is sharpened if it is kept. The pass a run gives by itself is run again.
    if (!record->hires.source.empty() || record->hires.mode == "upscaler") request.panel.hires = {};
    request.givenRegions    = std::move(request.panel.regions);
    request.givenRegionBase = request.panel.regionBase;
    request.freshSeed       = seed;
    return out;
}

}  // namespace vary
