#pragma once
// What the `list` command says of each thing that is installed: one document
// per list, printed as lines and written as JSON from the same values, so the
// two cannot say different things. Headless and without files: the command
// (HeadlessList.cpp) reads the lists and gives them here.
//
// A document is {"items": [...]} and, for a list that leaves files or folders
// out, {"notListed": [{"name", "reason"}]}. The first key of an item is what a
// command takes to name it: --model ID, --lora NAME, --controlnet NAME,
// --upscaler ID, --detector ID, --preset NAME.
#include "../controlnet/ControlNetCatalog.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../presets/Preset.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <nlohmann/json.hpp>

#include <string>
#include <string_view>
#include <vector>

namespace headless::listing {

using Json = nlohmann::ordered_json;

// The lists there are, as the command names them.
inline constexpr std::string_view kLists[] = {"models", "loras", "controlnets", "upscalers", "detectors", "presets"};
std::string listNames();   // "models, loras, ..."

// A model of a family this version does not run is listed with "runs": false;
// one whose folder is missing (deleted, a share not mounted) is not listed.
Json models(const std::vector<ImportedModel>& registered, const std::vector<MissingModel>& missing = {});
Json loras(const lora_catalog::Catalog& catalog);
Json controlNets(const std::vector<controlnet::Entry>& entries);
// `chosenId`: the upscaler of the settings; the one a run takes is "inUse".
Json upscalers(const std::vector<upscale::UpscalerInfo>& list, const std::string& chosenId);
Json detectors(const detect::Catalog& catalog);
Json presets(const std::vector<Preset>& list);

// The lines of a document: one per item, its first value then `key: value`
// for the others (yes / no, a list joined by commas; an empty value and the
// keys of `jsonOnly` are left out), then one line per thing not listed.
std::string lines(const Json& document, const std::vector<std::string_view>& jsonOnly = {});
// The keys the command leaves to the JSON: paths and whole prompts.
inline const std::vector<std::string_view> kJsonOnly = {"folder", "file", "prompt", "negative"};

} // namespace headless::listing
