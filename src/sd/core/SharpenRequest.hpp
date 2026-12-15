#pragma once
#include "GenerationParams.hpp"

#include <string>

// What a Sharpen detail is asked: the image and the second pass it is given.
// Headless (sharpen::requestFromRecord builds it, job/SharpenJobBuilder.hpp);
// sd::sharpenFile (sd/ort/Sharpen.hpp) runs it.
namespace sd {

struct SharpenRequest {
    std::string sourcePath;      // the image to sharpen
    std::string outputPath;      // the PNG written
    std::string modelDir;
    std::string prompt;          // as given to the text encoders: the image's own
    std::string negativePrompt;
    // The image's settings. width x height is the size it was made at, hires
    // the pass: on, its scale, strength and steps, the mode Pixel or Upscaler
    // (with its upscaler). No source image, no ControlNet, one image.
    GenerationParams params;
};

} // namespace sd
