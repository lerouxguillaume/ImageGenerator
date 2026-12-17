#pragma once
#include <array>
#include <cstddef>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

// The dataset of a LoRA training: a folder made for it, with images and,
// beside each, a `.txt` holding its caption. It is the format
// scripts/train_lora.py reads (scripts/lora_train_rules.py, `list_pairs`) and
// that of other training tools. No window, no process: covered by
// domain_tests. roadmap.md at f79a66f, "Training a LoRA", step 4.
//
// - What is in the folder is what trains: a caption is a file the user has
//   seen, never a rule applied when the training starts.
// - An image without a caption is not used. An image is taken out of a
//   training by a tick, kept in `dataset.json` in the folder.
// - Nothing here deletes an image file: the folder may hold originals.
namespace train {

// The image files of a dataset, by extension (case ignored): the script's list.
inline constexpr std::array<std::string_view, 4> kImageExtensions{".png", ".jpg", ".jpeg", ".webp"};
bool isImageFile(const std::filesystem::path& file);

// The caption file of an image: the same name with `.txt`. Two images with
// the same name and another extension (`a.png`, `a.jpg`) share one caption;
// addImage() never makes such a pair.
std::filesystem::path captionPathOf(const std::filesystem::path& image);

// The caption a caption file holds, as the script reads it: a byte order mark
// at the start dropped (a Windows editor), every run of blanks and line ends
// made one space, none at the ends. Empty: no caption.
std::string captionFromText(std::string_view fileText);

// The ticks of the dataset: the names of the images left out of a training.
inline constexpr const char* kDatasetFile = "dataset.json";

struct DatasetImage {
    std::filesystem::path file;
    std::string name;            // its file name, UTF-8: what dataset.json holds
    std::string caption;         // empty: none (no caption file, or an empty one)
    bool        leftOut = false; // taken out by the user's tick

    bool hasCaption() const { return !caption.empty(); }
    // Goes into a training: it has a caption and is not ticked out.
    bool used() const { return hasCaption() && !leftOut; }
    bool operator==(const DatasetImage&) const = default;
};

struct Dataset {
    std::filesystem::path     folder;
    std::vector<DatasetImage> images;   // in the order of their names, the script's

    std::size_t usedCount() const;
    std::size_t withoutCaption() const;
    const DatasetImage* find(std::string_view name) const;
};

// Reads the folder: its image files (not those of subfolders), each with its
// caption and its tick. A folder that is not there gives an empty dataset; a
// dataset.json that cannot be read gives no tick.
Dataset readDataset(const std::filesystem::path& folder);

// A name a dataset folder can take: not empty, no path separator, none of the
// characters Windows refuses in a file name, no blank or dot at the ends, not
// "." or "..".
bool validDatasetName(std::string_view name);

// Makes `<root>/<name>` and returns it; an empty path when the name is not
// valid, when the folder is already there, or when it cannot be made.
std::filesystem::path createDataset(const std::filesystem::path& root, std::string_view name);

// What adding an image gave: the copy's path, or why there is none.
struct AddResult {
    std::filesystem::path file;
    std::string           error;
    bool ok() const { return error.empty(); }
};

// Copies `source` into the dataset. The copy keeps the name, or takes
// `<name>_2`, `_3`... when an image of that name (whatever its extension) or a
// caption file of that name is there: nothing is overwritten and no two images
// share a caption. With a caption, its file is written too. The source is
// never changed.
AddResult addImage(const std::filesystem::path& folder, const std::filesystem::path& source,
                   std::string_view caption = {});

// Files given from outside (chosen in the file chooser, or dropped on the
// window): what of them goes into the dataset.
struct IncomingImage {
    std::filesystem::path image;
    std::filesystem::path captionFile;   // a `.txt` of the same name given with it; empty: none
    bool operator==(const IncomingImage&) const = default;
};
struct IncomingPlan {
    std::vector<IncomingImage> images;   // in the order given, none twice
    int ignored = 0;                     // a file that is not an image, nor the caption of an image given
    int folders = 0;                     // a folder given: not looked into (said apart, QA pass 44)
    int alreadyThere = 0;                // images given from the dataset's own folder
};
// - an image file (isImageFile, a regular file) is taken, unless it is in
//   `datasetFolder` itself: it is in the dataset already;
// - a `.txt` is the caption of the image given with it that has its folder
//   and its name; a `.txt` given without its image is ignored, and so is every
//   other file and every folder (a folder is not looked into);
// - the same path given twice counts once.
IncomingPlan planIncoming(const std::filesystem::path& datasetFolder,
                          const std::vector<std::filesystem::path>& given);

// Copies what the plan holds into the dataset with addImage(), each image
// with the caption its `.txt` holds (captionFromText). The names of the copies
// in `added`; the images that could not be copied counted in `failed`, the
// reason of the first in `firstError`.
struct IncomingResult {
    std::vector<std::string> added;
    int         failed = 0;
    std::string firstError;
};
IncomingResult addIncoming(const std::filesystem::path& datasetFolder, const IncomingPlan& plan);

// "3 files were not images and were left; 1 folder was left (only images are
// taken); 1 image is in this dataset already."
// Empty when there is nothing to say.
std::string incomingNote(const IncomingPlan& plan);

// Writes the caption file of an image of the dataset (written under another
// name first, which then takes the final one). An empty caption writes an
// empty file: the image has no caption again. false when it cannot be written.
bool writeCaption(const std::filesystem::path& image, std::string_view caption);

// Ticks an image out of the trainings, or back in, and writes dataset.json
// (names of files that are gone are dropped from it). false when no image of
// that name is in the folder or the file cannot be written.
bool setLeftOut(const std::filesystem::path& folder, std::string_view imageName, bool leftOut);

} // namespace train
