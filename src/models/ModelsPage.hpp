#pragma once
// The cards of the Models page: one per checkpoint, LoRA, guide (ControlNet),
// detector and upscaler, with what is said of it and why it cannot be used
// from there. Headless, covered by domain_tests; the page reads them through
// window::ModelsPage, which gives the lists as the window holds them.
//
// A card says what the thing is and what it allows; it does not repeat what
// the files cannot tell (a model's size on disk: slow to measure on a share).
#include "ModelSelection.hpp"
#include "../controlnet/ControlNetCatalog.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../lora/LoraPicks.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <string>
#include <string_view>
#include <vector>

namespace models_page {

// The tabs, in the page's order; their ids are those of the commands.
enum class Tab { Checkpoints, Loras, Guides, Upscalers };
inline constexpr std::string_view kTabIds[] = {"checkpoints", "loras", "guides", "upscalers"};
inline constexpr std::string_view kTabNames[] = {"Checkpoints", "LoRAs", "Guides", "Upscalers"};

struct Card {
    std::string id;       // what the commands take: a model's id, a LoRA's file name, a ControlNet's,
                          // a detector's or an upscaler's id
    std::string name;
    std::string kind;     // under the name: the family, what it reads, its factor
    std::string about;    // what it allows, the words it is called with, its description
    std::string whyNot;   // why it cannot be used from the page; "" when it can
    bool        inUse  = false;   // the model of Create, a LoRA ticked there, the upscaler in use
    bool        faint  = false;   // listed, but the app cannot use it (gone, a family it does not run)
    bool        forget = false;   // its entry can be taken out of the model list (its folder is gone)
    bool operator==(const Card&) const = default;
};

// The checkpoints of the list, newest first (ImportedModelRegistry::
// listNewestFirst()), then those of before the engine (`outdated`: imported
// again from their file, never forgotten), then those whose folder is
// missing. `currentId`: the model of Create.
std::vector<Card> checkpoints(const std::vector<ImportedModel>& newestFirst, const std::vector<MissingModel>& missing,
                              const std::string& currentId, const std::vector<MissingModel>& outdated = {});

// The LoRAs of the folder; `current`: the model of Create, null without one;
// `usedFiles`: the file names ticked there.
std::vector<Card> loras(const lora_catalog::Catalog& catalog, const models::Entry* current,
                        const std::vector<std::string>& usedFiles);
// The files of the LoRA folder that are not LoRAs the app can use, with why.
std::vector<Card> skippedLoras(const lora_catalog::Catalog& catalog);

std::vector<Card> guides(const std::vector<controlnet::Entry>& entries);
std::vector<Card> detectors(const std::vector<detect::DetectorInfo>& list);
// `chosenId`: the upscaler of the settings; the one a run takes is in use.
std::vector<Card> upscalers(const std::vector<upscale::UpscalerInfo>& list, const std::string& chosenId);

// "2026-12-14" of an ISO 8601 time, "" when it is not one.
std::string dayOf(const std::string& iso);

}  // namespace models_page
