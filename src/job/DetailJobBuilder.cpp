#include "DetailJobBuilder.hpp"

#include "../lora/LoraCatalog.hpp"
#include "../sd/core/RecordParams.hpp"

#include <utility>

namespace detail {

std::string FromRecord::whyNot() const {
    if (!ours)  return "This image has no settings of the app.";
    if (!model) return "Its model is not installed" + (modelName.empty() ? std::string(".") : ": " + modelName + ".");
    if (!model->vaeEncoder) return "Its model has no VAE encoder: it cannot redraw a face.";
    if (!detector)          return "No pose detector is installed.";
    if (!missingLoras.empty()) return "Its LoRA is not in the folder: " + missingLoras.front() + ".";
    return {};
}

FromRecord requestFromRecord(const gallery::GenerationRecord* record, const Installed& installed,
                             std::string sourcePath, std::string outputPath) {
    FromRecord out;
    sd::DetailRequest& request = out.request;
    request.sourcePath = std::move(sourcePath);
    request.outputPath = std::move(outputPath);

    if (const detect::DetectorInfo* found = detect::select(installed.detectors, detect::Task::Pose, "")) {
        request.detector = *found;
        out.detector     = true;
    }
    if (!record || record->otherTool.enabled) return out;
    out.ours      = true;
    out.modelName = record->modelName;

    // The strings the text encoders were given for the image.
    request.prompt         = record->compiledPrompt;
    request.negativePrompt = record->compiledNegative;
    sd::applyRecord(*record, request.params);

    for (const Installed::Model& m : installed.models)
        if (m.id == record->modelId) {
            out.model        = m;
            request.modelDir = m.dir;
            break;
        }

    // The record has the LoRAs' file names.
    if (out.model && !out.model->loraCompatible) {
        out.lorasLeftOut = !record->loras.empty();
        return out;
    }
    for (const auto& lora : record->loras) {
        const int file = lora_catalog::findByName(installed.loras, lora.file);
        if (file < 0) out.missingLoras.push_back(lora.file);
        else          request.params.loras.push_back({installed.loras[static_cast<std::size_t>(file)], lora.scale});
    }
    return out;
}

} // namespace detail
