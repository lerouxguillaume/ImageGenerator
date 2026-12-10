#pragma once
// One generation as the service runs it. Alone in its header so that the code
// that builds it (GenerationJobBuilder) needs neither OpenCV nor ONNX Runtime.
#include "../sd/core/GenerationParams.hpp"

#include <string>

struct GenerationJob {
    std::string prompt;
    std::string negativePrompt;
    std::string outputPath;
    GenerationParams params;
    std::string modelDir;
    bool loraCompatible = true;
    bool operator==(const GenerationJob&) const = default;
};
