#pragma once
// What the Create screen holds when Generate is clicked, and the Request the
// job builder takes from it. The window reads its controls into a Screen, one
// value each; what is decided between the two (the model's boosters, the
// regions' texts compiled, a mask only when one is painted, a seed locked only
// when there is one, the upscaler of the hires pass) is requestOf's, which
// domain_tests runs against the command line's job. No window.
#include "GenerationJobBuilder.hpp"
#include "../config/AppConfig.hpp"
#include "../controlnet/ControlCardState.hpp"
#include "../edit/EditSession.hpp"
#include "../inpaint/MaskCanvas.hpp"
#include "../models/ModelSelection.hpp"
#include "../recolour/RecolourFile.hpp"
#include "../upscale/HiresUpscalerFit.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace jobbuilder {

struct Screen {
    // The selected model, and where the run writes.
    models::Entry model;
    std::string   outputPath;

    // The prompt as typed (in Blocks, with its cut) and the tokenizer that
    // packs the blocks; null when its files could not be read.
    Prompt               typedPrompt;
    const ClipTokenizer* tokenizer = nullptr;

    // The panel's settings with the Edit's source and extension
    // (create::RunChoices and edit::Session), and the mask of the Edit (null: no Edit;
    // empty: nothing painted). It must outlive the Request.
    GenerationParams           panel;
    const inpaint::MaskCanvas* mask = nullptr;

    // The guide as a run takes it, and the boxes of Regions as typed.
    ControlConfig               control;
    std::vector<region::Region> regions;
    // The weight of the prompt alone over them, which an opened image gives.
    float                       regionBase = 0.0f;

    // The seed's switch and field, and a seed drawn for the case where the
    // field gives none.
    bool         seedLocked = false;
    std::string  seedText;
    std::int64_t freshSeed = 0;

    // The LoRAs ticked for the model's family (lora_catalog::Picks::forRun).
    std::vector<LoraEntry> loras;

    // The answer to the question about the hires upscaler's place on the card
    // (upscale::hiresFitQuestion): Ask when it was not asked.
    upscale::HiresRoute route = upscale::HiresRoute::Ask;
};

// The image to redraw, put in what the screen holds: the source, how much may
// change, the sides to extend, the mask and what its area starts from. No size is asked: the source
// decides. Nothing when there is no Edit. The session must outlive the Request.
void startFrom(Screen& screen, const edit::Session& edit);

// The guide as a run takes it: the ControlNet, the picture, how it is read and
// how strongly; none (not enabled) when no picture is given.
ControlConfig guideOf(const controlnet::CardState& guide);

// The painted area of that source given the session's colour, into
// `outputPath`. It holds its own copy of the mask, so it can wait.
recolour::Request recolourOf(const edit::Session& edit, const std::string& outputPath);

// The upscaler the hires pass of this run would use: the one of the settings,
// when hires is on, on a model that can run it, in the mode Upscaler as the
// model takes it (imagesize::hiresRun), unless the answer was "Pixel this
// time". Null otherwise, and when none is installed. Points into `upscalers`.
const upscale::UpscalerInfo* hiresUpscalerOf(const Screen& screen, const AppConfig& settings,
                                             const std::vector<upscale::UpscalerInfo>& upscalers);

// The Request of this screen. It points into `screen` (the mask) and into
// `upscalers`: both outlive it.
Request requestOf(const Screen& screen, const AppConfig& settings,
                  const std::vector<upscale::UpscalerInfo>& upscalers);

} // namespace jobbuilder
