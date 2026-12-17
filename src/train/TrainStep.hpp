#pragma once
#include "TrainChecks.hpp"
#include "TrainHistory.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <vector>

// The rules of the Train step of the Train screen that need no window: the
// fields a dataset opens with, the length as typed, which model is shown,
// whether Start is offered and why not, the rows of the checks, the line of a
// run that goes on and what its end says, and what removing an earlier
// training asks. No file is read here. Covered by domain_tests; the window's
// is window::TrainPage.
namespace train {

// ── The fields ───────────────────────────────────────────────────────────────

// What the step's fields hold for a dataset, as typed: kept until the app
// closes, one set per dataset.
struct Form {
    std::string name;
    std::string trigger;
    Preset      preset = Preset::Character;
    std::string length;    // the number of steps as typed
    std::string modelId;   // the model of the list; empty: the one modelFor() gives
    bool operator==(const Form&) const = default;
};

// The fields a dataset opens with. `freeName`: the name that replaces nothing
// (freeName() of the dataset's name), empty when the dataset's name cannot be
// a file name. `last`: the record of the dataset's newest training: its
// trigger word, its preset and its model are taken from it (Guillaume's
// choice over a word saved in the dataset or none: what the captions were
// written for stays). The length is the preset's.
Form firstForm(const std::string& freeName, const std::optional<RunRecord>& last);

// The name a dataset's fields hold once a training under `ran` has ended: the
// name that replaces nothing (`freeName`) when the field still names that
// training, as the step opened with; a name typed since stays (QA pass 44 saw
// the name of the training just made offered again, "already there").
std::string nameAfterRun(const Form& form, const std::string& ran, const std::string& freeName);

// The steps typed: 0 for an empty field (the preset's), nothing for what is
// not a whole number of steps from 1 to kMaxSteps.
inline constexpr int kMaxSteps = 100000;
std::optional<int> stepsTyped(std::string_view typed);
std::string        lengthRefusal(std::string_view typed);   // "" when it can be taken

// The settings of the checks and of the run.
Settings settingsOf(const Form& form);

// The model shown: `asked` (the field's, or the last training's) when it is in
// `trainable`, else Create's model when it is, else the first; "" for an
// empty list.
std::string modelFor(const std::vector<std::string>& trainable, const std::string& asked,
                     const std::string& create);

// ── Start ────────────────────────────────────────────────────────────────────

struct StartFacts {
    bool               training = false;    // a training runs now
    std::string        otherTask;           // why the Python packages are in use ("An import is running.")
    bool               jobOnCard = false;   // a job runs or waits on the card
    bool               model = false;       // a model to train on is shown
    std::string        length;              // as typed
    bool               checking = false;    // the checks of the fields shown have not answered
    const CheckReport* report = nullptr;    // their answer; null before one
};
// Why Start is not offered; "" when it is. One reason, the first of: the
// training that runs, the packages in use, a job on the card, no model, the
// length, the checks not done, their first blocker.
std::string whyNotStart(const StartFacts& facts);

// The card's line while a job holds it: the checks read the card as it is.
inline constexpr const char* kCardHeld =
    "A job is running on the graphics card: the training can start once it has ended.";
// What a job of the card says while a training runs.
inline constexpr const char* kCardTrained = "A LoRA training is using the graphics card.";

// ── The checks ───────────────────────────────────────────────────────────────

enum class CheckMark { Blocker, Warning, Fine };
struct CheckRow {
    CheckMark   mark = CheckMark::Fine;
    std::string line;     // the row
    std::string detail;   // on hover; may be empty
    bool operator==(const CheckRow&) const = default;
};
// A message as a row: its words up to the first ": ", the rest on hover.
CheckRow rowOf(CheckMark mark, const std::string& text);
// The rows of the checks: what cannot be passed, what is only said, then
// what is fine (the images that go in, the original file, the Python
// packages, the card), each only when nothing was said of it. `cardHeld`: a
// job of the line has the card (kCardHeld is said under them), so it is not
// said to be free (QA pass 44 saw it green beside "a job is running").
std::vector<CheckRow> checkRows(const CheckInput& input, const CheckReport& report, bool cardHeld = false);

// ── A run ────────────────────────────────────────────────────────────────────

enum class RunPhase { Preparing, Loading, Caching, Training };
// While it runs: "Loading the model", "Step 460 of 2,300 · 4 min so far, about
// 29 min left" (`time`, runTimeText's, may be empty).
std::string runLine(RunPhase phase, int step, int total, const std::string& time);
// The share done, 0 to 1; under 0 before the first step (not counted).
double runShare(RunPhase phase, int step, int total);

enum class RunEnd { Done, Stopped, Failed };
struct EndWords {
    std::string title;
    std::string text;
};
// What the notice says at the end. `folder`: the run's files; `files`: how
// many were written; `reason`: the trainer's own words for a failure.
EndWords endWords(RunEnd end, const std::string& name, const std::string& folder, int files,
                  const std::string& reason);

// ── The earlier trainings ────────────────────────────────────────────────────

// Its files alone can go: it is in the LoRA list and has files of its run.
bool canRemoveFiles(const RunEntry& run);
// The question asked in place: "Delete kael and its LoRA, 1.2 GB?", "Remove
// its 10 files, 850 MB? The LoRA stays."; "Delete kael, 3 MB?" for one not in
// the list.
std::string deleteAsk(const RunEntry& run);
std::string removeFilesAsk(const RunEntry& run);
// After a removal: "kael deleted: 12 files, 1.2 GB", with what was left.
std::string removedLine(const std::string& name, RunRemoval what, const RemovedRun& removed);

} // namespace train
