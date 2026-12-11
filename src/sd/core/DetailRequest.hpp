#pragma once
#include "GenerationParams.hpp"
#include "../../detail/DetailPlan.hpp"
#include "../../detect/DetectorCatalog.hpp"

#include <string>

// What a Detail is asked: the image, the model and the settings of the redraws.
// Headless (detail::requestFromRecord builds it, job/DetailJobBuilder.hpp);
// sd::detailFile (sd/ort/Detailer.hpp) runs it.
namespace sd {

// The strength of each redraw when nothing else is asked: enough to redraw the
// features, low enough to keep who it is and where they look.
inline constexpr float kDetailStrength = 0.5f;
// No more than this many regions are redrawn in one image.
inline constexpr int kDetailMaxRegions = 8;

struct DetailRequest {
    std::string sourcePath;      // the image to detail
    std::string outputPath;      // the PNG written, when something was redrawn
    std::string modelDir;
    std::string prompt;          // as given to the text encoders: the image's own
    std::string negativePrompt;
    // The settings of the redraws: steps, sampler, schedule, guidance, LoRAs,
    // seed (region i uses seed + i; under 0 = random). Size, source, mask,
    // strength, hires, ControlNet and the number of images are set here.
    GenerationParams     params;
    float                strength   = kDetailStrength;
    detail::Options      what;
    int                  maxRegions = kDetailMaxRegions;
    detect::DetectorInfo detector;   // a pose detector: it gives the points of faces and hands
    // Set: the source with the boxes found and their areas drawn is written
    // there, to look at what the detector saw.
    std::string          boxesPath;
    // With boxesPath: stop there. Nothing is redrawn and no model is loaded.
    bool                 boxesOnly = false;
};

} // namespace sd
