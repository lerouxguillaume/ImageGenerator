#include "TrainSetup.hpp"
#include "../family/ModelFamily.hpp"

#include "EpochSheet.hpp"     // sheetExists
#include "TrainImageFacts.hpp"
#include "TrainScreen.hpp"   // sameFolder
#include "../gpu/GpuMemoryMonitor.hpp"
#include "../import/ImportPlan.hpp"
#include "../import/PythonEnvManager.hpp"
#include "../import/SafetensorsInspector.hpp"
#include "../platform/SystemMemory.hpp"

#include <system_error>

namespace fs = std::filesystem;

namespace train {

CheckpointFile readCheckpointFile(const fs::path& file) {
    const SafetensorsInfo info = SafetensorsInspector::inspect(file);
    using Type = SafetensorsInfo::ModelType;
    CheckpointFile out;
    out.kind = !info.valid                         ? CheckpointKind::NotSafetensors
             : info.modelType == Type::Checkpoint ? CheckpointKind::Checkpoint
             : info.modelType == Type::LoRA       ? CheckpointKind::Lora
             : info.modelType == Type::VAE        ? CheckpointKind::Vae
             : info.modelType == Type::ControlNet ? CheckpointKind::ControlNet
             :                                      CheckpointKind::NotKnown;
    if (out.kind == CheckpointKind::Checkpoint) out.family = modelfamily::fromId(info.archArg());
    return out;
}

CheckInput gatherCheckInput(const SetupRequest& request) {
    std::error_code ec;
    CheckInput input;
    input.dataset = readDataset(request.dataset);
    for (const DatasetImage& image : input.dataset.images) input.facts.push_back(readImageFacts(image.file));
    input.settings  = request.settings;
    input.modelType = modelfamily::fromId(request.modelArch);

    // The original file: the one named, else the one the import recorded (a
    // model imported before the record existed has none).
    if (!request.checkpoint.empty())
        input.checkpointPath = request.checkpoint;
    else if (const auto source = import_plan::readFingerprint(request.modelDir))
        input.checkpointPath = source->path;
    input.checkpointFound = !input.checkpointPath.empty() && fs::is_regular_file(input.checkpointPath, ec);
    if (input.checkpointFound) {
        const CheckpointFile file = readCheckpointFile(input.checkpointPath);
        input.checkpointKind   = file.kind;
        input.checkpointFamily = file.family;
    }

    const PythonEnvManager env(request.venvBaseDir, request.scriptsDir / "requirements_import.txt");
    const std::optional<pyenv::State> installed = env.installedState();
    input.cudaPackages          = installed && pyenv::forTheCard(*installed) && env.isReady();
    input.datasetIsOutputFolder = sameFolder(request.dataset, request.outputDir);
    input.loraExists            = fs::exists(loraFile(request.loraDir, request.settings.name), ec);
    input.runFilesExist         = !epochFiles(request.loraDir, request.settings.name).empty();
    input.sheetExists           = sheetExists(request.loraDir, request.settings.name);
    input.card                  = gpu::readGpuMemory();
    input.systemFreeMb          = platform::availableSystemMemoryMb();
    {
        // The LoRA folder's disk, read from the nearest folder that is there:
        // the checks make nothing.
        fs::path there = request.loraDir;
        while (!there.empty() && !fs::exists(there, ec) && there != there.parent_path()) there = there.parent_path();
        const fs::space_info space = fs::space(there, ec);
        if (!ec) input.diskFreeMb = static_cast<std::int64_t>(space.available / (1024ull * 1024ull));
    }
    input.countTokens = request.countTokens;
    return input;
}

TrainRequest trainRequestOf(const SetupRequest& request, const CheckInput& input, const CheckReport& report) {
    TrainRequest run;
    run.checkpoint    = input.checkpointPath;
    run.datasetFolder = request.dataset;
    run.images        = report.images;
    run.loraDir       = request.loraDir;
    run.settings      = input.settings;
    run.modelId       = request.modelId;
    return run;
}

} // namespace train
