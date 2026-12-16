#pragma once
// The jobs that take a finished image and write another file. Headless: what
// is asked; GenerationService runs them.
#include "../sd/core/DetailRequest.hpp"
#include "../sd/core/SharpenRequest.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <string>
#include <vector>

// The Upscale action: one file of the gallery enlarged into a new file.
struct UpscaleJob {
    std::string           sourcePath;
    std::string           outputPath;
    upscale::UpscalerInfo upscaler;
    int                   scale = 4;   // 1 to the upscaler's own
};

// The Detail action (Fix faces in the window): the faces of one file of the
// gallery redrawn into a new file. The request is detail::requestFromRecord's
// (DetailJobBuilder.hpp).
struct DetailJob {
    sd::DetailRequest request;
};

// Sharpen detail: one file of the gallery enlarged and redrawn in part at the
// larger size, into a new file. The request is sharpen::requestFromRecord's
// (SharpenJobBuilder.hpp).
struct SharpenJob {
    sd::SharpenRequest request;
};

// A contact sheet: files of the gallery side by side in a new file.
struct SheetJob {
    std::vector<std::string> sourcePaths;
    std::string              outputPath;
};
