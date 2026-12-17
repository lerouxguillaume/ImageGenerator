#pragma once
// What was asked for while a job runs (generations, upscales, faces to fix,
// images to sharpen, areas to recolour, sheets of images, the sheet of a
// training's files), in the order it was asked.
// Each is whole: its job was built at the press, so what the screen holds
// afterwards does not change it. Headless: what starts them, one at a time,
// is window::JobQueue.
//
//  - The first asked is the first to go; how the one before ended (done,
//    failed, cancelled) does not matter.
//  - One can be removed, or all; the one that runs is not in the line.
#include "GenerationJob.hpp"
#include "ImageJobs.hpp"
#include "../train/EpochSheet.hpp"
#include "../create/RunChoices.hpp"
#include "../recolour/RecolourFile.hpp"

#include <optional>
#include <string>
#include <variant>
#include <vector>

namespace jobbuilder { struct Request; }

namespace jobs {

// The kinds of job that wait in one line for the one worker.
using AnyJob = std::variant<GenerationJob, UpscaleJob, DetailJob, SharpenJob, recolour::Request, SheetJob,
                            train::EpochSheetJob>;

// The file it writes (the sheet's, for a training's files); the image it is
// made from, "" for a generation and for a sheet, which has several.
const std::string& outputOf(const AnyJob& job);
std::string        sourceOf(const AnyJob& job);
// What it is called while it runs ("Generating", "Upscale ×2", "Fix faces"),
// and when it fails.
std::string doingOf(const AnyJob& job);
std::string failedTitleOf(const AnyJob& job);

struct Waiting {
    int           id = 0;    // given by add()
    std::string   command;   // which asked for it, told of its end
    std::string   title;     // for Activity: waitingTitle, waitingNote
    std::string   note;
    AnyJob        job;
    create::Run   run;       // of a generation
};

class WaitingLine {
public:
    const std::vector<Waiting>& entries() const { return entries_; }
    bool empty() const { return entries_.empty(); }

    // Returns its id, which no other ever has.
    int add(Waiting request);
    // The one that goes now, taken out; none when the line is empty.
    std::optional<Waiting> next();
    // The one removed; none when it is not there (it has started).
    std::optional<Waiting> remove(int id);
    // All of them, removed.
    std::vector<Waiting> clear();

private:
    std::vector<Waiting> entries_;
    int                  lastId_ = 0;
};

// What a request is called in Activity: its prompt on one line, as written
// and without the model's boosters (the page cuts it to its room).
std::string waitingTitle(const jobbuilder::Request& request);
// "Animagine XL · 832 x 1216 · 3 images"; no size for a model that has one.
std::string waitingNote(const std::string& modelName, const GenerationParams& params);

}  // namespace jobs
