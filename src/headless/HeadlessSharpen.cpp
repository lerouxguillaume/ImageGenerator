#include "HeadlessSharpen.hpp"

#include "BadCommandLine.hpp"
#include "BusyCard.hpp"
#include "CommandFailure.hpp"
#include "CommandSettings.hpp"
#include "GenerateFlags.hpp"
#include "HeadlessArgs.hpp"
#include "Interrupt.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../job/SharpenJobBuilder.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../managers/Logger.hpp"
#include "../sd/core/SdModelConfig.hpp"
#include "../sd/ort/Sharpen.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

using namespace headless;

int runSharpen(int argc, char** argv, sd::Pipeline& pipeline) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    if (!*in || !*out) throw BadCommandLine("sharpen needs --in and --out");
    const Settings settings = readSettings(argc, argv);
    Logger::info(settingsLine(settings));

    const std::optional<gallery::GenerationRecord> record = gallery::readRecord(std::filesystem::path(in));
    sharpen::Installed installed;
    // The image's own model, never another (no --model): when it is not
    // installed, the refusal below says so in the window's words.
    if (record && !record->otherTool.enabled) {
        if (const auto dir = installedModelFolderOf(*record)) {
            const sd::ModelConfig config = sd::readModelConfig(*dir).orThrow();
            installed.models = {{record->modelId, record->modelName, *dir, config.type,
                                 {config.vaeEncoderAvailable, config.loraCompatible, config.hiresCapable,
                                  config.pixelHiresCapable}}};
        }
    }
    for (const lora_catalog::Entry& lora :
         lora_catalog::scan(folderOf(argc, argv, "--loras-dir", settings.config.loraBaseDir)).loras)
        installed.loras.push_back(lora.path);
    installed.cardMb = gpu::readGpuMemory().totalMb;
    const char* id   = argValue(argc, argv, "--upscaler", "");
    if (!hasFlag(argc, argv, "--no-upscaler")) {
        const std::string dir  = folderOf(argc, argv, "--upscalers-dir", settings.config.upscalerDir).string();
        const auto        list = upscale::scan(dir);
        const upscale::UpscalerInfo* chosen = upscale::select(list, *id ? id : settings.config.upscalerId);
        if (*id && (!chosen || chosen->id != id)) throw BadCommandLine(std::string("no upscaler with id ") + id);
        if (chosen) installed.upscaler = *chosen;
    } else if (*id) {
        throw BadCommandLine("sharpen: --upscaler or --no-upscaler, not both");
    }

    sharpen::FromRecord made = sharpen::requestFromRecord(record ? &*record : nullptr, installed, in, out);
    if (!made.whyNot.empty()) {
        // The command was typed right: the image is what is refused, in its
        // own words, without the help a mistyped flag points to.
        const std::string refused = std::string("sharpen: ") + in + ": " + made.whyNot;
        Logger::info(refused);
        std::cerr << refused << "\n";
        return 1;
    }
    HiresConfig& hires = made.request.params.hires;
    if (auto v = argValue(argc, argv, "--scale"))    hires.scale    = floatOf("--scale", v);
    if (auto v = argValue(argc, argv, "--strength")) hires.strength = floatOf("--strength", v);
    if (hires.scale <= 1.0f || hires.scale > 2.0f) throw BadCommandLine("--scale: above 1, to 2");
    if (hires.strength <= 0.0f || hires.strength > 1.0f) throw BadCommandLine("--strength: above 0, to 1");

    Logger::info("=== sharpen ===");
    Logger::info(std::string("in=") + in + "  out=" + out + "  model=" + made.request.modelDir
                 + "  scale=" + std::to_string(hires.scale) + "  strength=" + std::to_string(hires.strength)
                 + "  upscaler=" + (installed.upscaler ? installed.upscaler->id : "none"));

    if (busyCardRefused(argc, argv, "sharpen")) return kBusyCardExitCode;
    failure::Notes notes;
    try {
        sd::RunHooks hooks;
        hooks.notes     = &notes;
        hooks.stopToken = stopToken();
        if (!sd::sharpenFile(pipeline, made.request, hooks)) return kStoppedExitCode;
    } catch (const std::exception& e) {
        reportFailure("sharpen", e);
        return 1;
    }
    reportNotes(notes);
    std::cout << "sharpen OK: " << out << "\n";
    return 0;
}
