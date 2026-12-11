#pragma once
// What a ControlNet folder says about itself (controlnet.json, written by
// scripts/export_controlnet.py). Kept free of ONNX Runtime so the parsing rules
// are covered by the headless domain tests.
#include "../failure/Failure.hpp"
#include <string>
#include "../enum/enums.hpp"

namespace sd {

struct ControlNetInfo {
    ModelType   type          = ModelType::SD15;   // the family of UNet it was made for
    std::string onnxFile      = "controlnet.onnx";
    int         downResiduals = 0;                 // corrections for skip connections (12 on SD 1.5)
};

// Reads <dir>/controlnet.json. An Input failure naming the folder when it is
// missing, is not a ControlNet's, or cannot be used.
failure::Result<ControlNetInfo> loadControlNetInfo(const std::string& dir);

} // namespace sd
