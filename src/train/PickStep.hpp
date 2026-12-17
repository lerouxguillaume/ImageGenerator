#pragma once
// The Pick the best step of the Train screen, headless: which training it is
// on, why its sheet cannot be made, why a file cannot be put in the LoRA list
// or tried, and its words. The sheet itself is EpochSheet's (the files, where
// the images go, the settings of an image, how it is made); its run is a job
// of the waiting line (EpochSheetJob). The page is window::PickPage.
#include "EpochSheet.hpp"
#include "TrainHistory.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace train {

inline constexpr std::size_t kNoRun = static_cast<std::size_t>(-1);

// The training the step is on, in `runs` (the dataset's, then those of no
// known dataset): the one asked for (a row's Pick the best, or the step's
// menu) when it is there and has files, else the first with files. kNoRun
// when none has.
std::size_t pickedRun(const std::vector<RunEntry>& runs, std::string_view asked);

// What says whether the sheet can be made now.
struct SheetFacts {
    std::string cardHeld;          // a training holds the card (JobQueue::cardHeld): its words
    std::size_t files = 0;         // of the training
    bool        modelThere = false;   // the model it was trained on is in the model list
    std::string modelId;           // that model, as its record says ("" when it says none)
    bool        sheetGoing = false;   // its sheet runs or waits in the line
    std::string prompt;            // as typed
};
// "" when it can. In this order: the card, the files, the model, a sheet
// going, the prompt.
std::string whyNotSheet(const SheetFacts& facts);

// What says whether the file picked can be put in the LoRA list now.
struct UseFacts {
    int         picked = -1;       // the image picked, in the sheet's order; -1: none
    std::size_t kept   = kNoEpoch; // which file the LoRA of the list is (keptEpoch)
    bool        training = false;  // a training runs (its own files may be written)
    bool        jobOnCard = false; // a job runs or waits: a model may be loaded with that LoRA
};
// "" when it can.
std::string whyNotUse(const UseFacts& facts);

// Under the grid: which file the LoRA list has. `there`: a LoRA of that name
// is in the LoRA folder.
//   In the LoRA list: file 3 of 10.
//   The LoRA kael in the LoRA list is none of these files.
//   No LoRA named "kael" in the LoRA list.
std::string keptLine(std::string_view name, bool there, std::size_t kept, const std::vector<EpochFile>& epochs);

// Asked once more before a file takes the place of a LoRA of that name that is
// none of the training's files (nothing could put it back); "" when there is
// nothing to ask (the LoRA is one of them, or there is none).
std::string useAsk(std::string_view name, bool there, std::size_t kept, const EpochFile& picked);

// The notice of a file put in the list, and of its Undo:
//   kael is now file 3 of 10 (the LoRA list).
//   kael is file 10 of 10 (the last) again.
std::string usedLine(std::string_view name, const EpochFile& epoch);
std::string undoneLine(std::string_view name, const EpochFile& epoch);

// Why the LoRA cannot be tried in Create; "" when it can.
std::string whyNotTry(bool there, bool modelThere);

// The line under the prompt: what the images will be made with, or were.
//   The images will be made with 28 steps, guidance 5, Euler a, 832 x 1216 (Create's settings).
//   These images: 28 steps, guidance 5, Euler a, 832 x 1216, seed 777.
std::string willLine(const GenerationParams& params, bool createModel);
std::string madeLine(const std::string& settings);

// What a sheet's end says on the page, by how it ended: done (where the file
// with all of them is), stopped (what stays), failed (the reason is the
// job's notice; what stays).
enum class SheetEndKind { Done, Stopped, Failed };
std::string sheetEndLine(SheetEndKind kind, bool keptEarlier, std::size_t made, std::size_t count,
                         const std::filesystem::path& sheet);

} // namespace train
