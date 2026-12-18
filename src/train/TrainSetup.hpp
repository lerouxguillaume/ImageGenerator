#pragma once
#include "TrainChecks.hpp"
#include "TrainRun.hpp"

#include <filesystem>
#include <functional>
#include <string>

// What the checks before a training are given, gathered from the computer:
// the dataset's files, the model's original file, the Python packages, the
// card, the memory, the disk. One place for the window (window::TrainPage) and
// the command line (train start). It reads files, starts the
// environment's Python once and reads the card: run it off the UI thread.
// The rules themselves are train::checkTraining (TrainChecks.hpp).
namespace train {

struct SetupRequest {
    std::filesystem::path dataset;      // absolute
    Settings              settings;
    std::string           modelId;      // the model of the list, for the run's record
    std::string           modelArch;    // a family id (modelfamily::fromId), as the registry says
    std::filesystem::path modelDir;     // the imported model's folder
    // The model's original .safetensors when the user named it; empty: the
    // one the import recorded (import_source.json), when there is one.
    std::string           checkpoint;
    std::filesystem::path loraDir;      // absolute
    std::filesystem::path outputDir;    // absolute
    std::filesystem::path scriptsDir;
    std::filesystem::path venvBaseDir;  // platform::localDataDir()
    // The app's count of tokens; empty: the caption lengths are not checked.
    std::function<int(const std::string&)> countTokens;
};

// What a file is, by its header alone, as the import reads it
// (SafetensorsInspector): nothing of its weights is read, and a file that is
// not a safetensors one (a .ckpt, a text file) is NotSafetensors. The family
// of a checkpoint, when its header says it.
struct CheckpointFile {
    CheckpointKind           kind = CheckpointKind::NotKnown;
    std::optional<ModelType> family;
};
CheckpointFile readCheckpointFile(const std::filesystem::path& file);

// Takes the readings now. The card is read as it is: the caller gives the
// app's own models back first, or they count as "in use".
CheckInput gatherCheckInput(const SetupRequest& request);

// The run of a report that can start.
TrainRequest trainRequestOf(const SetupRequest& request, const CheckInput& input, const CheckReport& report);

} // namespace train
