#pragma once
#include "TrainDataset.hpp"
#include "TrainImageFacts.hpp"
#include "enum/enums.hpp"
#include "gpu/GpuMemory.hpp"
#include <optional>

#include <cstdint>
#include <filesystem>
#include <functional>
#include <string>
#include <string_view>
#include <vector>

// The checks before a LoRA training: what cannot be passed, what is only said,
// which images go in, how many steps and about how long. One function of what
// it is given: no file is read, no reading is taken here, so every case is a
// domain test. roadmap.md at f79a66f, "Training a LoRA", step 4.
namespace train {

// What is trained. A style (many images, no trigger word) is not offered yet:
// its settings were never tried.
enum class Preset { Character, OutfitOrObject };

// The settings of scripts/train_lora.py that the presets set: those of the one
// training that was run (roadmap.md at f79a66f, "Training a LoRA", steps 1 and 3).
struct PresetNumbers {
    int   rank    = 16;
    float alpha   = 8.0f;
    float lr      = 1e-4f;
    // The length, in steps, when the settings give none: the one that was run
    // (23 images, each seen 100 times).
    int   steps   = 2300;
    // The number of images training guides give for this kind of LoRA.
    // Outside it the result may not be good; ours is one run of 23.
    int minImages = 15;
    int maxImages = 30;
};
PresetNumbers numbersOf(Preset preset);

struct Settings {
    std::string name;      // the LoRA's file name, without extension
    std::string trigger;   // the trigger word; may be empty
    Preset      preset = Preset::Character;
    // The length: the number of steps, whatever the number of images. 0 or
    // less: the preset's.
    int         steps = 0;
};

// The files a run writes along the way, the last one included: evenly spaced,
// one a step for a run of fewer steps. scripts/lora_train_rules.py,
// `spaced_ends`.
inline constexpr int kFilesOfARun = 10;
int stepsOf(const Settings& settings);
int filesOf(int steps);

// The caption the trainer encodes: the trigger word first, unless one of the
// caption's tags (cut at the commas) is it. scripts/lora_train_rules.py,
// `with_trigger`.
std::string captionWithTrigger(std::string_view caption, std::string_view trigger);

// The size an image is trained at: never enlarged, scaled down when its area
// is above 1024 x 1024, then each side cut to a multiple of 64.
// scripts/lora_train_rules.py, `train_size`. Not known for a size not known.
ImageSize trainedSize(ImageSize image);
// The trainer refuses an image trained under 256 pixels on a side.
inline constexpr int kMinTrainedSide = 256;
// Under this on its shorter side an image is said to be small: the trainer
// never enlarges, and SDXL is trained at about 1024. Our figure, not measured.
inline constexpr int kSmallSide = 768;

// A caption past this is cut by the trainer's text encoders (diffusers'
// `encode_prompt`: 77 tokens with the start and the end).
inline constexpr int kCaptionTokens = 75;

// Measured on 2026-12-09 on an RTX 4070 SUPER, 23 images, the defaults;
//each with a margin.
inline constexpr std::int64_t kCardNeededMb   = 7400;   // torch's own at the peak: 7.2 GB reserved
inline constexpr std::int64_t kSystemNeededMb = 9000;   // 6.8 to 7.6 GB while the checkpoint loads
inline constexpr std::int64_t kEpochFileMb    = 86;     // 85.4 MB per epoch
inline constexpr std::int64_t kDiskMarginMb   = 200;
inline constexpr double       kSecondsPerStep = 0.85;
inline constexpr double       kSecondsAround  = 30.0;   // loading, the captions and images encoded

// What the header of the model's original file says the file is.
enum class CheckpointKind { Checkpoint, NotSafetensors, Lora, Vae, ControlNet, NotKnown };

struct CheckInput {
    Dataset                 dataset;
    std::vector<ImageFacts> facts;      // one per image of the dataset, in its order
    Settings                settings;

    std::optional<ModelType> modelType = ModelType::SDXL;   // nothing: a family the app does not know
    bool        checkpointFound = false;   // the .safetensors is where import_source.json says
    std::string checkpointPath;            // for the message
    // Of a file that is found, read from its header (train::gatherCheckInput,
    // with the import's SafetensorsInspector). The trainer's Python loads the
    // file itself: one that is not a safetensors checkpoint failed late in
    // there with a torch error, and a .ckpt is a pickle, which the import
    // never gives to Python either.
    CheckpointKind           checkpointKind = CheckpointKind::Checkpoint;
    std::optional<ModelType> checkpointFamily;   // nothing: the header does not say
    bool        cudaPackages    = false;   // the Python packages are ready, and those for the card
    bool        datasetIsOutputFolder = false;
    bool        loraExists      = false;   // a file of that name is in the LoRA folder
    bool        runFilesExist   = false;   // files of a training of that name are there (train::epochFiles): the training removes them
    bool        sheetExists     = false;   // a sheet of that name is there (train::sheetExists): the training removes it

    // The card: taken with the app's own models given back, or the app's
    // models count as "in use". Not detected: nothing is said about it.
    gpu::GpuMemory card;
    std::int64_t   systemFreeMb = -1;   // -1: not known, nothing is said
    std::int64_t   diskFreeMb   = -1;   // of the LoRA folder's disk; -1: not known

    // The tokens of a text, as the app counts them under the prompt. Empty:
    // the caption lengths are not checked.
    std::function<int(const std::string&)> countTokens;
};

enum class Finding {
    // What cannot be passed.
    NameNotValid, NotSdxl, CheckpointMissing, CheckpointNotAModel, CheckpointOtherFamily, LightPackages, DatasetIsOutputFolder, NoUsableImage,
    // What is only said.
    NoCaption, TooSmallToTrain, NotReadable, TooFewImages, TooManyImages, CaptionTooLong,
    CaptionsAllTheSame, NoTriggerWord, SmallImages, SameFileTwice, CardSmall, CardBusy,
    SystemMemoryShort, DiskShort, LoraExists,
};

// What a training under a name that is taken does to what is there, for a
// line that asks before it: "replaces the LoRA and removes the files of its
// training and their sheet". Empty when the name is free. The warning of
// Finding::LoraExists says the same as a thing that will happen.
std::string whatReplacingTakes(const CheckInput& in);

struct Message {
    Finding     finding;
    std::string text;
    bool operator==(const Message&) const = default;
};

struct CheckReport {
    std::vector<Message>     blockers;
    std::vector<Message>     warnings;
    // The images that go into the training, by name, in the dataset's order:
    // a caption, not ticked out, readable, large enough for the trainer.
    std::vector<std::string> images;
    int         steps   = 0;
    int         files   = 0;     // the files the run writes
    double      seenTimes = 0.0; // steps / images: how many times each image is seen
    double      seconds = 0.0;
    std::string timeText;   // "about 33 min"; empty without a step

    bool canStart() const { return blockers.empty(); }
    bool has(Finding finding) const;
    // The training would replace a LoRA or remove the files of a training of
    // that name. It is only said, but a start needs the user's yes to it: a
    // second click in the window, --replace on the command line.
    bool replaces() const { return has(Finding::LoraExists); }
};

CheckReport checkTraining(const CheckInput& input);

// "about 40 s", "about 33 min", "about 2 h 25 min".
std::string aboutDuration(double seconds);

} // namespace train
