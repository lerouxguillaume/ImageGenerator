#include "ControlNetInfo.hpp"
#include "../family/ModelFamily.hpp"
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace sd {

failure::Result<ControlNetInfo> loadControlNetInfo(const std::string& dir) {
    const std::string jsonPath = dir + "/controlnet.json";
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec))
        return failure::input("ControlNet folder not found: " + dir);
    if (!std::filesystem::exists(jsonPath, ec))
        return failure::input("Not a ControlNet folder (no controlnet.json): " + dir);
    // What the file says wrong is thrown to the catch below, which names the
    // file: the JSON library's refusals come the same way.
    try {
        std::ifstream f(jsonPath);
        if (!f) throw std::runtime_error("cannot open file");
        const auto j = nlohmann::json::parse(f);
        if (!j.is_object()) throw std::runtime_error("top level is not a JSON object");
        if (j.value("kind", "") != "controlnet") throw std::runtime_error("\"kind\" is not \"controlnet\"");

        ControlNetInfo info;
        const std::string type = j.value("type", "");
        if (const auto family = modelfamily::fromId(type)) info.type = *family;
        else throw std::runtime_error("unsupported type \"" + type + "\"");

        info.onnxFile      = j.at("components").at("controlnet").at("onnx").get<std::string>();
        info.downResiduals = j.at("down_block_residuals").get<int>();
        // A file name, not a path: the graph is read from this folder only.
        if (info.onnxFile.empty() || std::filesystem::path(info.onnxFile).filename().string() != info.onnxFile)
            throw std::runtime_error("\"onnx\" is not a file name");
        if (info.downResiduals < 1 || info.downResiduals > 64)
            throw std::runtime_error("\"down_block_residuals\" is out of range");
        return info;
    } catch (const std::exception& e) {
        return failure::input("ControlNet " + jsonPath + " cannot be used: " + e.what());
    }
}

} // namespace sd
