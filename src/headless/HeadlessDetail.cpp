#include "HeadlessDetail.hpp"

#include "BadCommandLine.hpp"
#include "BusyCard.hpp"
#include "CommandSettings.hpp"
#include "GenerateFlags.hpp"
#include "CommandFailure.hpp"
#include "HeadlessArgs.hpp"
#include "../detect/DetectorCatalog.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../job/DetailJobBuilder.hpp"
#include "../managers/Logger.hpp"
#include "../sd/core/SdModelConfig.hpp"   // readModelConfig(): what the model can do
#include "../sd/ort/Detailer.hpp"

#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace headless;

int runDetail(int argc, char** argv, sd::Pipeline& pipeline) {
    const char* in  = inputArg(argc, argv, "");
    const char* out = outputArg(argc, argv, "");
    if (!*in || !*out)
        throw BadCommandLine("detail needs --in and --out");

    std::optional<gallery::GenerationRecord> record;
    if (const auto text = gallery::readPngText(std::filesystem::path(in), gallery::kRecordKeyword))
        record = gallery::recordFromJson(*text);

    const std::optional<ModelChoice> modelArg = modelChoice(argc, argv);
    const char* promptArg = argValue(argc, argv, "--prompt");
    if (!record && (!modelArg || !promptArg))
        throw BadCommandLine(std::string("detail: no generation data in ") + in
                                    + ": give --model (or --model-dir) and --prompt");

    // Checked above: without a record, both --model and --prompt are given.
    // NOLINTBEGIN(bugprone-unchecked-optional-access)
    const std::string modelDir = modelArg ? modelArg->dir : modelFolderOf(*record);
    const std::string modelId  = modelArg ? modelArg->id : std::filesystem::path(modelDir).filename().string();
    // An image with data: the request the window's Detail builds from it
    // (detail::requestFromRecord), on the model the command runs with; every
    // flag below is applied over it and wins. The image's LoRAs and the
    // detector are found the command's way (addLoras, as generate --from-image:
    // a name inside the LoRA folder only; --detector).
    sd::DetailRequest request;
    bool lorasLeftOut = false;
    if (record) {
        detail::Installed::Model model{record->modelId, modelDir};
        // A model.json that cannot be read: sd::detailFile says so.
        if (const auto cfg = sd::readModelConfig(modelDir)) {
            model.vaeEncoder     = cfg.value().vaeEncoderAvailable;
            model.loraCompatible = cfg.value().loraCompatible;
        }
        detail::FromRecord built = detail::requestFromRecord(&*record, {{model}, {}, {}});
        lorasLeftOut = built.lorasLeftOut;
        request      = std::move(built.request);
        request.params.loras.clear();
    }
    request.sourcePath = in;
    request.outputPath = out;
    request.modelDir   = modelDir;
    const Settings settings = readSettings(argc, argv);
    Logger::info(settingsLine(settings));
    // NOLINTEND(bugprone-unchecked-optional-access)
    std::vector<std::string> notes;
    CommandPrompts prompts = runPrompts(argc, argv, settings, modelId, request.modelDir,
                                        record ? &*record : nullptr, notes);
    request.prompt         = std::move(prompts.positive);
    request.negativePrompt = std::move(prompts.negative);

    GenerationParams& p = request.params;
    if (!record) {
        p.seed = 0;   // a run that can be made again
        applyModelSettings(argc, argv, settings, modelId, p, notes);
    }
    if (auto v = argValue(argc, argv, "--seed"))
        p.seed = resolveSeed(v, record ? std::optional<std::int64_t>(record->seed) : std::nullopt);
    if (auto v = argValue(argc, argv, "--steps"))       p.numSteps      = intOf("--steps", v, 1);
    if (auto v = argValue(argc, argv, "--sampler"))     p.sampler       = samplerOf(v);
    if (auto v = argValue(argc, argv, "--schedule"))    p.schedule      = scheduleOf(v);
    if (auto v = argValue(argc, argv, "--guidance"))    p.guidanceScale = floatOf("--guidance", v);
    if (auto v = argValue(argc, argv, "--cfg-rescale")) p.cfgRescale    = floatOf("--cfg-rescale", v);
    // A model that takes no LoRA: the image's are left out, as in the window.
    const bool loraFlag = argValue(argc, argv, "--lora") || argValue(argc, argv, "--lora-file");
    if (lorasLeftOut && !loraFlag)
        std::cerr << "warning: the model takes no LoRA: the image's LoRAs are left out\n";
    addLoras(argc, argv, lorasLeftOut ? std::nullopt : record,
             folderOf(argc, argv, "--loras-dir", settings.config.loraBaseDir), p);

    if (auto v = argValue(argc, argv, "--strength")) request.strength   = floatOf("--strength", v);
    if (auto v = argValue(argc, argv, "--max-regions")) request.maxRegions = intOf("--max-regions", v);
    request.what.faces = !hasFlag(argc, argv, "--no-faces");
    request.what.hands = hasFlag(argc, argv, "--hands");
    if (!request.what.faces && !request.what.hands)
        throw BadCommandLine("detail: --no-faces without --hands leaves nothing to redraw");
    if (auto v = argValue(argc, argv, "--boxes")) request.boxesPath = v;
    request.boxesOnly = hasFlag(argc, argv, "--boxes-only");
    if (request.boxesOnly && request.boxesPath.empty())
        throw BadCommandLine("--boxes-only needs --boxes FILE");

    const std::string dir = folderOf(argc, argv, "--detectors-dir", settings.config.detectorDir).string();
    const char*       id  = argValue(argc, argv, "--detector", "");
    const detect::Catalog catalog = detect::scan(dir);
    for (const detect::Rejected& r : catalog.rejected)
        std::cerr << "detector not usable: " << r.reason << "\n";
    const detect::DetectorInfo* detector = detect::select(catalog.detectors, detect::Task::Pose, id);
    if (!detector) throw BadCommandLine("no pose detector in " + dir);
    if (*id && detector->id != id) throw BadCommandLine(std::string("no pose detector named ") + id);
    request.detector = *detector;

    Logger::info("=== detail ===");
    if (!notes.empty()) Logger::info(notesLine(notes));
    Logger::info(std::string("in=") + in + "  out=" + out + "  model=" + request.modelDir
                 + "  strength=" + std::to_string(request.strength)
                 + "  steps=" + std::to_string(p.numSteps) + "  seed=" + std::to_string(p.seed)
                 + (record && !argValue(argc, argv, "--steps") && !argValue(argc, argv, "--seed")
                        ? "  (settings of the image)" : ""));

    // --boxes-only runs the detector alone, on the processor.
    if (!request.boxesOnly && busyCardRefused(argc, argv, "detail")) return kBusyCardExitCode;
    sd::DetailOutcome outcome;
    failure::Notes runNotes;   // `notes` above are those of the settings
    try {
        sd::RunHooks hooks;
        hooks.notes = &runNotes;
        outcome = sd::detailFile(pipeline, request, hooks);
    } catch (const std::exception& e) {
        reportFailure("detail", e);
        return 1;
    }
    reportNotes(runNotes);
    const std::string found = std::to_string(outcome.faces) + " face(s), " + std::to_string(outcome.hands)
                            + " hand(s) found";
    if (request.boxesOnly) {
        std::cout << "detail: boxes written to " << request.boxesPath << " (" << found << ")\n";
        return 0;
    }
    if (!outcome.written()) {
        std::cout << "detail: nothing redrawn, no file written (" << found << ")\n";
        return 2;
    }
    std::cout << "detail OK: " << out << "  (" << found << "; " << outcome.facesRedrawn
              << " face(s), " << outcome.handsRedrawn << " hand(s) redrawn)\n";
    return 0;
}
