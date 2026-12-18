#pragma once
// What the Import view of the Models page says: what a chosen file is and why
// it cannot be imported, the steps of a run with the one it is in, the checks
// of the model, the line for Activity and the end. Headless, covered by
// domain_tests; window::ImportPage reads the importer (ModelImporter, the
// command's too) and gives these to the page.
#include "ModelImporter.hpp"
#include "SafetensorsInspector.hpp"

#include <string>
#include <vector>

namespace import_view {

// What the importer says of a run, as read on the window's thread.
struct Facts {
    ModelImporter::State                     state   = ModelImporter::State::Idle;
    ModelImporter::State                     stopped = ModelImporter::State::Idle;   // getStoppedPhase()
    ModelImporter::Leaves                    leaves  = ModelImporter::Leaves::NotPlanned;   // getLeaves()
    bool                                     replaces = false;                       // getReplaces()
    bool                                     controlNet = false;                     // what the file is
    int                                      exportStep  = 0;
    int                                      exportTotal = 0;
    std::string                              exportName;                             // "UNet"
    std::vector<ModelImporter::VerifyCheck>  checks;
};

enum class Mark { Waiting, Now, Done, Failed, Cancelled };

struct Check {
    std::string name;     // "unet"
    std::string status;   // "OK", "Warning", "Failed", "Skipped"
    std::string detail;
    bool        bad = false;   // Warning or Failed: shown in its colour
    bool operator==(const Check&) const = default;
};

struct Step {
    std::string        name;     // "Convert"
    Mark               mark = Mark::Waiting;
    std::string        detail;   // the conversion's "UNet 3 of 4"; "" for none
    std::vector<Check> checks;   // under "Check the model" only, which no list has for now
    bool operator==(const Step&) const = default;
};

// The steps of a run, in their order: three for a model (Analyze the file,
// Set up Python, Convert), four for a ControlNet (Export in place of Convert,
// then Validate the files). Before a run, all waiting; Done, all done; Failed
// or Cancelled, those before the step it stopped in done, that one marked.
std::vector<Step> steps(const Facts& facts);

// The file as its header says it: "SDXL · F16", "ControlNet · SD 1.5 · F16";
// "" when it is not known (an import still tells, it reads the whole file).
std::string whatItIs(const SafetensorsInfo& info);
// Why this file is not imported here; "" when it can be. `chosen`: a file was
// chosen (an empty field gives its own reason).
std::string whyNotFile(bool chosen, const SafetensorsInfo& info);
// A LoRA: the view offers to open the LoRA folder.
bool isLora(const SafetensorsInfo& info);

// The line of Activity while a run goes on: "Convert, UNet 1 of 4".
std::string runningLine(const Facts& facts);
// The end of a run, as the view and the notice say it; "" before the end.
std::string endTitle(const Facts& facts);

}  // namespace import_view
