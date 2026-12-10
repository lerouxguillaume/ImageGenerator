#pragma once
#include "TrainChecks.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

// A run of scripts/train_lora.py as the app starts it: where its files go, its
// arguments, and what its output lines say. No process: covered by
// domain_tests. LoraTrainer runs it.
namespace train {

struct TrainRequest {
    std::filesystem::path    checkpoint;      // the model's original .safetensors
    std::filesystem::path    datasetFolder;
    std::vector<std::string> images;          // CheckReport::images: the file names to train on
    std::filesystem::path    loraDir;         // the app's LoRA folder
    Settings                 settings;
    std::string              modelId;         // the model of the list; only for the run's record (TrainHistory.hpp)
};

// The files of a training, for a LoRA named `name` in the LoRA folder:
//
//   <loraDir>/<name>.safetensors          the LoRA the app lists
//   <loraDir>/<name>_epochs/              what the run writes (the LoRA list
//                                         does not look into folders):
//       <name>-000001.safetensors ...     the file of each epoch but the last
//       <name>.safetensors                the last epoch
//       images.txt                        the images it was trained on
//       train.log                         the script's whole output
//       run.json                          what the run says of itself (TrainHistory.hpp)
//
// The script writes into the folder only. The LoRA of the list is a copy of
// the last epoch, made once the run has ended well: a run that fails or is
// cancelled leaves a LoRA of that name as it was.
std::filesystem::path epochsFolder(const std::filesystem::path& loraDir, std::string_view name);
std::filesystem::path loraFile(const std::filesystem::path& loraDir, std::string_view name);
std::filesystem::path runOutputFile(const std::filesystem::path& loraDir, std::string_view name);
std::filesystem::path imageListFile(const std::filesystem::path& loraDir, std::string_view name);
std::filesystem::path trainLogFile(const std::filesystem::path& loraDir, std::string_view name);

// A name is taken when its LoRA or its run's folder is there: a training under
// it would replace the one and write into the other.
bool nameTaken(const std::filesystem::path& loraDir, std::string_view name);
// The name the app proposes for a training: `base` when it is not taken, else
// the first of `base_2`, `base_3`... that is not. So a training the user did
// not name replaces nothing; a name that is taken is the user's own choice,
// and is asked once more before the start (CheckReport::replaces).
std::string freeName(const std::filesystem::path& loraDir, std::string_view base);

// The text of images.txt: one file name a line.
std::string imageListText(const std::vector<std::string>& names);

// The command, after the Python: the script and its arguments, with the
// preset's numbers.
std::vector<std::string> scriptArguments(const TrainRequest& request, const std::filesystem::path& script);

// One line of the script's output.
struct OutputLine {
    enum class Kind {
        Text,       // anything else: for the log
        Loading,    // PROGRESS:loading
        Caching,    // PROGRESS:caching
        Training,   // PROGRESS:training:<step>/<total>
        Saved,      // PROGRESS:saved:<file>
        Done,       // PROGRESS:done
        Error,      // ERROR:<message>
        Progress,   // a PROGRESS: line this version does not know: not shown
    };
    Kind        kind  = Kind::Text;
    int         step  = 0;
    int         total = 0;
    std::string text;   // the file of Saved, the message of Error, the line of Text
    bool operator==(const OutputLine&) const = default;
};
OutputLine parseOutputLine(std::string_view line);

} // namespace train
