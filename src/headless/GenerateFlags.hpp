#pragma once
// The flags of generate turned into the job it runs (parseGenerate), and the
// readers its flags share with detail. No ONNX Runtime, no OpenCV: in the
// domain library, so that the domain tests can check that the command line
// builds the window's job (jobbuilder::build). Running it is HeadlessGenerate.cpp's.
#include "CommandSettings.hpp"
#include "HeadlessArgs.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../job/GenerationJob.hpp"
#include "../upscale/UpscalePlan.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace headless {

// `folder / name` when `name` (of a record: a LoRA, a ControlNet, a model id)
// is a plain file name; nothing when it has a separator, a ':' or is "..".
std::optional<std::filesystem::path> inFolder(const std::filesystem::path& folder, const std::string& name);

// --from-image FILE: its generation data; throws when it has none.
gallery::GenerationRecord readRecord(const char* file);

// The folder of the model an image was made with (the registry, else a folder
// of that name next to the imported models); nothing when it is not installed.
std::optional<std::string> installedModelFolderOf(const gallery::GenerationRecord& record);
// The same, for a command that can be given another model: throws when it is
// not installed, saying which flags give one.
std::string modelFolderOf(const gallery::GenerationRecord& record);

// The model a command line names (--model ID or --model-dir DIR): its folder,
// id and display name. Nothing when neither is given.
struct ModelChoice {
    std::string dir;
    std::string id;
    std::string name;
};
std::optional<ModelChoice> modelChoice(int argc, char** argv);
// The model of the app's list with that id; throws in the name of `flag`,
// with the ids there are.
ModelChoice modelOfId(const std::string& id, const std::string& flag);

// --lora / --lora-file (--lora-scale), else the LoRAs of `record`, into `p`.
void addLoras(int argc, char** argv, const std::optional<gallery::GenerationRecord>& record,
              const std::filesystem::path& lorasDir, GenerationParams& p);

// The steps and CFG scale of the settings for the model, where no flag gives them.
void applyModelSettings(int argc, char** argv, const Settings& settings, const std::string& modelId,
                        GenerationParams& p, std::vector<std::string>& notes);

// The model's quality boosters of the settings; none with --no-boosters.
std::vector<std::string> boostersOf(int argc, char** argv, const Settings& settings, const std::string& modelId);
// The boosters added to --prompt, as a note of the log.
void noteBoosters(const std::vector<std::string>& added, std::vector<std::string>& notes);
// The prompts of detail (commandPrompts).
CommandPrompts runPrompts(int argc, char** argv, const Settings& settings, const std::string& modelId,
                          const std::string& modelDir, const gallery::GenerationRecord* record,
                          std::vector<std::string>& notes);
// The log line of what was taken from the settings.
std::string notesLine(const std::vector<std::string>& notes);

// One generation as the flags of generate describe it: the job
// jobbuilder::build() made of them, as it makes the window's.
struct GenerateRun {
    GenerationJob      job;
    std::optional<int> cancelAfter;   // --debug-cancel-after-steps
    bool               gpuErrorExit = false;   // --debug-gpu-error-exit
    std::string        ortProfile;             // --debug-ort-profile PREFIX; empty: off
    std::string        fromImageNote; // what --from-image or --preset took, for the log
    std::vector<std::string> notes;   // what was taken from the settings, for the log
    std::vector<std::string> changed; // what build()'s rules changed of what was asked, said as warnings
    // --then-upscale ID: the upscaler, found before anything is loaded.
    std::optional<upscale::UpscalerInfo> thenUpscale;
};

// The flags of generate (also those of one line of a sequence file); see GenerateFlags.cpp.
GenerateRun parseGenerate(int argc, char** argv, const Settings& settings, const char* defaultOut);

} // namespace headless
