#include "HeadlessImageTools.hpp"

#include "CommandLine.hpp"
#include "CommandSettings.hpp"
#include "HeadlessArgs.hpp"
#include "Interrupt.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../gallery/RecordHistory.hpp"
#include "../managers/Logger.hpp"
#include "../recolour/RecolourFile.hpp"
#include "../sd/ort/Upscaler.hpp"
#include "../sheet/ContactSheet.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

using namespace headless;

int runUpscale(int argc, char** argv, sd::Pipeline& pipeline) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    const char* id  = argValue(argc, argv, "--upscaler", "");
    if (!*in || !*out)
        throw std::invalid_argument("upscale needs --in and --out");
    const Settings settings = readSettings(argc, argv);
    Logger::info(settingsLine(settings));
    const std::string dir = folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir).string();

    // Without --upscaler: the one chosen in the window, as a click on Upscale uses.
    const auto list = upscale::scan(dir);
    const upscale::UpscalerInfo* chosen = upscale::select(list, *id ? id : settings.config.upscalerId);
    if (!chosen) throw std::invalid_argument("no upscaler (.onnx) in " + dir);
    if (*id && chosen->id != id) throw std::invalid_argument(std::string("no upscaler with id ") + id);
    int scale = chosen->scale;
    if (auto v = argValue(argc, argv, "--scale")) scale = intOf("--scale", v);
    if (scale < 1 || scale > chosen->scale)
        throw std::invalid_argument("--scale must be between 1 and the upscaler's own scale");

    try {
        if (!sd::upscaleFile(pipeline, in, out, *chosen, scale, {}, stopToken())) return kStoppedExitCode;
    } catch (const std::exception& e) {
        Logger::error(std::string("upscale failed: ") + e.what());
        std::cerr << "upscale failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "upscale OK: " << out << "\n";
    return 0;
}

int runSheet(int argc, char** argv) {
    const std::vector<std::string> in = argValues(argc, argv, {"--in"});
    const char* out = outputArg(argc, argv, "");
    if (in.size() < 2 || !*out)
        throw std::invalid_argument("sheet needs --in with two images or more, and --out");
    int cell = sheet::kDefaultCell;
    if (auto v = argValue(argc, argv, "--cell-size")) cell = intOf("--cell-size", v);
    if (cell < sheet::kMinCell || cell > sheet::kMaxCell)
        throw std::invalid_argument("--cell-size must be between " + std::to_string(sheet::kMinCell) + " and "
                                    + std::to_string(sheet::kMaxCell));
    try {
        sheet::writeSheet(in, out, cell);
    } catch (const std::exception& e) {
        Logger::error(std::string("sheet failed: ") + e.what());
        std::cerr << "sheet failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "sheet OK: " << out << "  (" << in.size() << " images)\n";
    return 0;
}

int runRecolour(int argc, char** argv) {
    recolour::Request request;
    request.sourcePath = inputArg(argc, argv, "");
    request.outputPath = outputArg(argc, argv, "");
    request.maskPath   = argValue(argc, argv, "--mask", "");
    const char* colour = argValue(argc, argv, "--colour", "");
    if (request.sourcePath.empty() || request.outputPath.empty() || request.maskPath.empty() || !*colour)
        throw std::invalid_argument("recolour needs --in, --mask, --colour RRGGBB and --out");
    const auto parsed = inpaint::colourFromHex(colour);
    if (!parsed) throw std::invalid_argument(std::string("--colour: six hex digits (RRGGBB), not ") + colour);
    request.colour = *parsed;
    if (auto v = argValue(argc, argv, "--mask-feather")) request.feather = maskFeatherOf(v);
    try {
        recolour::recolourFile(request);
    } catch (const std::exception& e) {
        Logger::error(std::string("recolour failed: ") + e.what());
        std::cerr << "recolour failed: " << e.what() << "\n";
        return 1;
    }
    std::cout << "recolour OK: " << request.outputPath << "\n";
    return 0;
}

int runInfo(int argc, char** argv) {
    const char* in = operandOf(argc, argv);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(in, ec)) {
        std::cerr << "info: no such file: " << in << "\n";
        return 1;
    }
    const auto record = gallery::readAnyRecord(in);
    if (!record) {
        std::cout << "No generation data in " << in << "\n";
    } else {
        // The model is not looked for: nothing here says "not installed".
        for (const auto& row : gallery::summarize(*record, true))
            std::cout << row.label << (row.block ? "\n  " : "  ") << row.value << "\n";
    }
    if (hasFlag(argc, argv, "--chain")) {
        std::cout << "HISTORY\n";
        for (const auto& step : gallery::history(std::filesystem::path(in)))
            std::cout << "  " << step.file << "  " << step.what << "\n";
    }
    return 0;
}
