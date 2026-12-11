#pragma once
#include "../config/AppConfig.hpp"
#include "../job/GenerationJob.hpp"
#include "../job/Task.hpp"
#include "../gallery/ImageMetadata.hpp"
#include "../import/ImportedModelRegistry.hpp"
#include "../lora/LoraCatalog.hpp"
#include "../sd/core/GenerationParams.hpp"

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <mutex>
#include <stop_token>
#include <string>
#include <string_view>
#include <vector>

// The sheet of the epochs: one image per file a training wrote along the way,
// on the same prompt and seed, side by side, to choose the file to keep by
// eye. The rules (which files, where the images go, the settings of an image)
// and the runner. No SFML, no model: what makes an image and what writes the
// sheet are handed in, so domain_tests covers it with stand-ins.
namespace train {

// One file of a run (TrainRun.hpp: the run's folder).
struct EpochFile {
    int                   number = 0;   // 1 for the first file written, in order
    int                   of     = 0;   // how many files the run has
    std::filesystem::path file;
    bool operator==(const EpochFile&) const = default;
};

// The files of the run named `name`, in the order they were written:
// `<name>-000001.safetensors` ... by their number, then `<name>.safetensors`
// (the last epoch) when it is there. Empty when the run's folder is not there
// or holds none. A numbered file of another name is not taken. Never throws.
std::vector<EpochFile> epochFiles(const std::filesystem::path& loraDir, std::string_view name);

// Under an image of the sheet: "3 of 10", and "10 of 10 (the last)".
std::string epochLabel(const EpochFile& epoch);

// Where the sheet's files go, in the run's folder (the gallery never sees
// them):
//   <name>_epochs/sheet/<file's stem>.png   the image made with one file
//   <name>_epochs/<name>_sheet.png          all of them side by side
std::filesystem::path sheetImageFile(const std::filesystem::path& loraDir, std::string_view name,
                                     const EpochFile& epoch);
std::filesystem::path sheetFile(const std::filesystem::path& loraDir, std::string_view name);
// Where a sheet is made, before it takes the place of the one before:
//   <name>_epochs/sheet.new/<file's stem>.png
//   <name>_epochs/sheet.new/<name>_sheet.png
std::filesystem::path sheetMakingImageFile(const std::filesystem::path& loraDir, std::string_view name,
                                           const EpochFile& epoch);
std::filesystem::path sheetMakingFile(const std::filesystem::path& loraDir, std::string_view name);

// The files of the sheet of the run named `name`, whole or not: the .png files
// of `sheet/` and `sheet.new/` and the file of the sheet. Never throws.
std::vector<std::filesystem::path> sheetFiles(const std::filesystem::path& loraDir, std::string_view name);

// Whether the run named `name` has a sheet, whole or not: what removeSheet
// would remove. The checks before a training say so. Never throws.
bool sheetExists(const std::filesystem::path& loraDir, std::string_view name);

// Removes the sheet of the run named `name`: its files (sheetFiles), and the
// two folders when nothing else is in them. A training does it at its start: it writes the run's files anew,
// and the images of the sheet before would be shown as theirs. Returns how
// many files went. Never throws.
int removeSheet(const std::filesystem::path& loraDir, std::string_view name);

// Removes the files of the run named `name` (epochFiles: the numbered ones and
// the last). A training does it at its start, after the user agreed to replace
// the name: it writes them one by one, and stopped half-way it would leave its
// first files among the later ones of the training before, with nothing to
// tell them apart on the sheet (QA pass 33, F4). The LoRA of the list is not
// one of them. Returns how many files went. Never throws.
int removeEpochFiles(const std::filesystem::path& loraDir, std::string_view name);

// ── What a LoRA file says of itself ──────────────────────────────────────────

// The header's text and its `__metadata__` entries: the readers of the LoRA
// list (lora/LoraCatalog.hpp), under their names here.
using lora_catalog::safetensorsHeaderText;
using lora_catalog::safetensorsMetadata;

// The trigger word a LoRA trained in the app carries (`imagegen.trigger_word`),
// empty when the file has none.
std::string triggerWordOf(const std::filesystem::path& loraFile);

// Which file of the run the LoRA of the list is: the one with the same header
// (each file of a run has its own epoch and step in it). kNoEpoch when the
// LoRA of the list is not there or is none of them.
inline constexpr std::size_t kNoEpoch = static_cast<std::size_t>(-1);
std::size_t keptEpoch(const std::filesystem::path& loraDir, std::string_view name,
                      const std::vector<EpochFile>& epochs);

// Makes `epoch` the LoRA of the list: its file copied over
// `<loraDir>/<name>.safetensors`, under another name first, so that the list
// never reads half a file and a copy that fails leaves the LoRA as it was. The
// run's own files are not touched. Returns what went wrong, or an empty text.
std::string keepEpoch(const std::filesystem::path& loraDir, std::string_view name, const EpochFile& epoch);

// A prompt with the trigger word in it: `text` as it is when the word is
// already there (anywhere in it), else the word put first. An empty word
// changes nothing.
std::string withTriggerWord(const std::string& text, std::string_view word);

// The prompt the page proposes: the trigger word and a plain scene. Without a
// trigger word, the scene alone.
std::string proposedSheetPrompt(std::string_view trigger);

// The seed the page proposes: always the same, so that the sheets of two runs
// can be compared.
inline constexpr std::int64_t kSheetSeed = 777;

// The seed of a sheet, from the text of the page's field: the number typed,
// else `fresh` (the field empty, not a number, negative or too long for 64
// bits), as an unlocked seed of the Generate screen. One seed for the whole
// sheet: the files are compared on the same image.
struct SheetSeed {
    std::int64_t value = kSheetSeed;
    bool         drawn = false;   // `fresh` was taken
};
SheetSeed sheetSeed(const std::string& fieldText, std::int64_t fresh);

// What the Generate screen has that a sheet's image takes.
struct SheetBasis {
    GenerationParams     panel;               // the Generate screen's settings as they stand
    bool                 sameModel = false;   // it is on the model the LoRA was trained on
    bool                 panelSdxl = false;   // it is on an SDXL model
    const ModelDefaults* defaults  = nullptr; // of the LoRA's model, in config.json; may be null
    int                  globalSteps    = 20; // config.json's, when the model has none
    float                globalGuidance = 7.f;
    std::string          negative;            // the screen's negative prompt, as typed
    std::string          screenModel;         // the model the screen is on, for the page's note; empty: none
};

// The settings of one image of the sheet: the sampler, the schedule and the
// guidance details of the Generate screen as they stand; its steps, guidance
// and size too when it is on the LoRA's model. On another model the steps and
// guidance are those the screen would take on selecting the LoRA's model (its
// own in config.json, else the global ones), and on a model of another family
// the size is the model's own (0 x 0). Always one image, no LoRA (the runner
// adds the epoch's), no Edit source, mask, extension, hires, ControlNet or
// regions, and `seed`.
GenerationParams sheetParams(const SheetBasis& basis, std::int64_t seed);

// "28 steps, guidance 5, Euler a, 832 x 1216" ("the model's own size" for 0 x 0).
std::string sheetSettingsLine(const GenerationParams& params);

// The same line for an image already made, from what its PNG records, with its
// seed: "28 steps, guidance 5, Euler a, 832 x 1216, seed 777". The page shows
// it for the images of a sheet made before, whose settings may not be those a
// new sheet would take.
std::string madeSettingsLine(const gallery::GenerationRecord& record);
// Of the image in `image`; empty when it is not there or records nothing.
std::string madeSettingsLine(const std::filesystem::path& image);

// The job of one image of the sheet, built by jobbuilder::build: `prompt` as
// typed on the sheet's page, with the model's quality boosters as the Generate
// screen adds them; the negative prompt of the Generate screen when it is on
// the LoRA's model, else the model's own of config.json (none without one);
// sheetParams(); the epoch's file as the one LoRA, at 1.0; written to
// `item.making`.
struct SheetAsk {
    ImportedModel model;    // the SDXL model the LoRA was trained on
    SheetBasis    basis;
    std::string   prompt;
    std::int64_t  seed = kSheetSeed;
};
struct SheetItem;
GenerationJob sheetJob(const SheetAsk& ask, const SheetItem& item);

// ── The runner ───────────────────────────────────────────────────────────────

struct SheetItem {
    EpochFile             epoch;
    std::filesystem::path image;    // sheetImageFile: where it is in the end
    std::filesystem::path making;   // sheetMakingImageFile: where it is made
};

struct SheetRequest {
    std::vector<SheetItem> items;        // in the order of the sheet
    std::filesystem::path  sheet;        // sheetFile
    std::filesystem::path  sheetMaking;  // sheetMakingFile
};
// The request of the sheet of `epochs`.
SheetRequest sheetRequest(const std::filesystem::path& loraDir, std::string_view name,
                          const std::vector<EpochFile>& epochs);

// A whole sheet of these items is there: the file of the sheet and an image
// per item, none older than its LoRA file (a training of the same name since
// has written other files: its images are no longer theirs).
bool sheetIsWhole(const SheetRequest& request);

// Makes the image of one item into `item.making`, blocking. `step` is set as the image forms.
// Returns what went wrong, or an empty text; a stop asked through `stop` ends
// it early with an empty text.
using SheetImageMaker = std::function<std::string(const SheetItem& item, std::stop_token stop,
                                                  std::atomic<int>& step)>;
// Writes the images side by side into one file; throws std::exception when it
// cannot (sheet::writeSheet).
using SheetWriter = std::function<void(const std::vector<std::string>& images, const std::string& sheet)>;

// The images one after the other on a thread of its own, then the sheet, made
// beside the sheet before (`making`, `sheetMaking`) and put in its place when
// every image is made. A run that ends before that (stopped, an image that
// fails, the app closed) leaves a whole sheet made before as it was and drops
// its own images (keptEarlier()); without a whole sheet before, its images
// take the place of what was there, so that no mix of two sheets is left.
class EpochSheetRunner {
public:
    enum class State { Idle, Running, Done, Failed, Cancelled };

    EpochSheetRunner(SheetImageMaker makeImage, SheetWriter writeSheet);
    // Stops a run that is going and waits for it.
    ~EpochSheetRunner();
    EpochSheetRunner(const EpochSheetRunner&)            = delete;
    EpochSheetRunner& operator=(const EpochSheetRunner&) = delete;

    // false when one is running, when there are fewer than two items (a
    // sheet of one image compares nothing), or when the request does not say
    // where the sheet is made.
    bool start(SheetRequest request);
    // Asks the image being made to stop; the run ends as Cancelled. Not at
    // once when the image's model is being loaded: the load ends first.
    void cancel();
    // cancel() was called on the run that is going.
    bool stopAsked() const { return stopAsked_.load(); }
    // The run ended before its last image and left the whole sheet made
    // before in place.
    bool keptEarlier() const { return keptEarlier_.load(); }

    State state() const { return state_.load(); }
    bool  isRunning() const { return state_.load() == State::Running; }
    int   current() const { return current_.load(); }   // 1-based: the image being made
    int   count() const { return count_.load(); }
    int   step() const { return step_.load(); }         // of the image being made
    // Why it failed; empty otherwise.
    std::string status() const;
    // The images made so far, in order: where they are made while the run
    // goes, where they are once it has ended (none when keptEarlier()).
    std::vector<std::filesystem::path> images() const;

private:
    void run(const SheetRequest& request, const std::stop_token& stop);

    SheetImageMaker    makeImage_;
    SheetWriter        writeSheet_;
    std::atomic<State> state_{State::Idle};
    std::atomic<int>   current_{0};
    std::atomic<int>   count_{0};
    std::atomic<int>   step_{0};
    std::atomic<bool>  stopAsked_{false};
    std::atomic<bool>  keptEarlier_{false};
    mutable std::mutex mutex_;
    std::string        status_;
    std::vector<std::filesystem::path> images_;
    // Last member: its thread is stopped and joined before the rest goes.
    jobs::Task         task_{"sheet"};
};

} // namespace train
