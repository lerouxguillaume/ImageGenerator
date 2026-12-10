#pragma once
// From what the Generate screen holds to the job the service runs: the rules
// applied at that one boundary (the seed, the size asked for, the LoRAs, the
// hires mode the model can run, the mask, the ControlNet). No window, no file,
// no model: covered by domain_tests. ImageGeneratorController::launchGeneration
// gathers the Request and starts the job.
#include "GenerationJob.hpp"
#include "../enum/enums.hpp"
#include "../import/ImportedModelRegistry.hpp"   // ModelCapabilities
#include "../prompt/Prompt.hpp"
#include "../region/RegionPlan.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <cstdint>
#include <string>
#include <vector>

class ClipTokenizer;

namespace jobbuilder {

// The seed of a run. With the lock on and a usable value in the field, that
// value (the run can be repeated). Otherwise `fresh`, drawn by the caller, and
// `drawn` is true: the caller writes it into the field, so that the user sees
// which seed made the image, and takes the lock off (a locked seed that cannot
// be used, negative or too long for 64 bits, must not hold the one drawn).
struct Seed {
    std::int64_t value = 0;
    bool         drawn = false;
};
Seed resolveSeed(bool locked, const std::string& fieldText, std::int64_t fresh);

// The LoRAs ticked in the list, each with its strength (1 when the list of
// strengths is shorter). A tick past the end of `available` is ignored, and so
// is a tick on a file the list does not show (`shown`: the LoRAs of the other
// family keep their ticks for when a model of that family is selected again;
// a file past the end of `shown` counts as shown).
std::vector<LoraEntry> tickedLoras(const std::vector<std::string>& available,
                                   const std::vector<bool>&        selected,
                                   const std::vector<float>&       scales,
                                   const std::vector<bool>&        shown = {});

struct Request {
    // The prompt as typed (also the image's data), the model's quality
    // boosters, and the tokenizer that packs a prompt in blocks into chunks
    // (null when its files could not be read): build() compiles the strings
    // the text encoder gets (prompt::compileForRun).
    Prompt                   typedPrompt;
    std::vector<std::string> boosters;
    const ClipTokenizer*     tokenizer = nullptr;
    std::string              outputPath;

    // The selected model.
    std::string       modelDir;
    std::string       modelId;
    std::string       modelName;
    ModelType         modelType = ModelType::SD15;
    ModelCapabilities capabilities;

    // The panel's settings as they stand (size fields committed).
    GenerationParams panel;

    // The CONTROLNET card (inert when off) and where the detectors are.
    ControlConfig control;
    std::string   detectorDir;

    // The REGIONS card: whether it is on, and its layout with the texts of its
    // parts as the text encoder gets them.
    bool         regionsOn = false;
    region::Card regionCard;

    // The mask painted on the Edit source; null when nothing is painted.
    const std::vector<std::uint8_t>* maskGrey = nullptr;
    int maskW = 0;
    int maskH = 0;

    bool         seedLocked = false;
    std::string  seedText;
    std::int64_t freshSeed = 0;   // used only when the field gives no seed

    std::vector<LoraEntry> loras;   // tickedLoras()

    // Hires mode "Upscaler": the upscaler to run and where; null = none
    // installed, or the user answered "Pixel this time".
    const upscale::UpscalerInfo* hiresUpscaler = nullptr;
    bool upscalerOnCpu = false;
};

struct Built {
    GenerationJob job;
    Seed          seed;
};

// The rules:
// - prompt: the typed prompt with the boosters, compiled for the run
//   (prompt::compileForRun); the negative, the typed one compiled;
// - size: an Edit asks for none (the pipeline takes the source's), a model with
//   one size neither (0 x 0); otherwise the size asked for, as the family can
//   run it (imagesize::effective);
// - mask: only with an Edit source;
// - extension (outpainting): only with an Edit source, on a model whose UNet
//   and VAE encoder take other sizes;
// - regions: those of the card when it is on, one per part with a text (a card
//   without any text is a plain run); none when it is off. The weight of the
//   prompt alone is not set from the window: 0;
// - LoRAs: none on a model that cannot take them;
// - hires: Pixel and Upscaler become Latent on a model whose VAE encoder has a
//   fixed size (the request is then stale state or a preset, the window does
//   not offer them); Upscaler without an upscaler becomes Pixel.
Built build(const Request& request);

} // namespace jobbuilder
