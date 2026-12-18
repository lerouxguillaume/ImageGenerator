#include "ImportView.hpp"

namespace import_view {

namespace {

using State = ModelImporter::State;

// A model is converted and each part checked as it is saved: three steps. A
// ControlNet is still exported to ONNX, and its files validated after: four.
// "Check the model" is the place of a check by a run, which no import makes
// since the conversion (the engine's, roadmap_engine.md step 2): the importer
// keeps its state and its checks for it, and no list shows it.
constexpr const char* kNames[] = {"Analyze the file", "Set up Python", "Export", "Validate the files",
                                  "Check the model"};
constexpr int kConvertAt = 2;

const char* nameOf(int i, bool controlNet) { return i == kConvertAt && !controlNet ? "Convert" : kNames[i]; }

// The place of a phase in the list; -1 for a state that is not one.
int indexOf(State s) {
    switch (s) {
        case State::Analyzing:       return 0;
        case State::SettingUpPython: return 1;
        case State::Exporting:       return 2;
        case State::Validating:      return 3;
        case State::Verifying:       return 4;
        default:                     return -1;
    }
}

Check checkOf(const ModelImporter::VerifyCheck& c) {
    using S = ModelImporter::VerifyCheck::Status;
    Check out{c.name, "OK", c.detail, false};
    switch (c.status) {
        case S::Ok:   break;
        case S::Warn: out.status = "Warning"; out.bad = true; break;
        case S::Fail: out.status = "Failed"; out.bad = true; break;
        case S::Skip: out.status = "Skipped"; break;
    }
    return out;
}

std::string exportDetail(const Facts& f) {
    if (f.exportTotal <= 0) return {};
    std::string text = f.exportName.empty() ? std::string("step") : f.exportName;
    return text + " " + std::to_string(f.exportStep) + " of " + std::to_string(f.exportTotal);
}

}  // namespace

std::vector<Step> steps(const Facts& f) {
    const int count = f.controlNet ? 4 : 3;
    int       at    = -1;
    Mark      there = Mark::Now;
    if (f.state == State::Done) at = count;
    else if (f.state == State::Failed) { at = indexOf(f.stopped); there = Mark::Failed; }
    else if (f.state == State::Cancelled) { at = indexOf(f.stopped); there = Mark::Cancelled; }
    else at = indexOf(f.state);
    // Failed before any phase (another import holds the lock): the first is
    // where it stopped.
    if (at < 0 && (f.state == State::Failed || f.state == State::Cancelled)) at = 0;
    // Stopped in a phase this list does not show: its last step.
    if (at >= count && f.state != State::Done) at = count - 1;

    std::vector<Step> out;
    for (int i = 0; i < count; ++i) {
        Step step;
        step.name = nameOf(i, f.controlNet);
        step.mark = at < 0 ? Mark::Waiting : i < at ? Mark::Done : i == at ? there : Mark::Waiting;
        if (i == kConvertAt && step.mark != Mark::Waiting && step.mark != Mark::Done) step.detail = exportDetail(f);
        if (i == 4)   // not reached while no list has that step
            for (const ModelImporter::VerifyCheck& c : f.checks) step.checks.push_back(checkOf(c));
        out.push_back(std::move(step));
    }
    return out;
}

std::string whatItIs(const SafetensorsInfo& info) {
    if (!info.valid) return {};
    const bool controlNet = info.modelType == SafetensorsInfo::ModelType::ControlNet;
    const bool known      = info.architecture != SafetensorsInfo::Architecture::Unknown;
    if (info.modelType == SafetensorsInfo::ModelType::LoRA) return "LoRA";
    if (!known && !controlNet) return {};
    std::string text = controlNet ? "ControlNet" : "";
    if (known) text += (text.empty() ? "" : " \xc2\xb7 ") + std::string(info.architectureName());
    if (!info.dtype.empty()) text += " \xc2\xb7 " + info.dtype;
    return text;
}

bool isLora(const SafetensorsInfo& info) {
    return info.valid && info.modelType == SafetensorsInfo::ModelType::LoRA;
}

std::string whyNotFile(bool chosen, const SafetensorsInfo& info) {
    if (!chosen) return "Choose a .safetensors file first.";
    if (!info.valid)
        return "This file cannot be read as a model" + (info.error.empty() ? std::string(".") : ": " + info.error + ".");
    if (isLora(info)) return "A LoRA is not imported: put it in the LoRA folder.";
    return {};
}

std::string runningLine(const Facts& f) {
    const int at = indexOf(f.state);
    if (at < 0) return {};
    const std::string detail = at == kConvertAt ? exportDetail(f) : std::string();
    return std::string(nameOf(at, f.controlNet)) + (detail.empty() ? "" : ", " + detail);
}

std::string endTitle(const Facts& f) {
    switch (f.state) {
        case State::Done:      return f.controlNet ? "Imported: it is in the guides" : "Imported: it is in the model list";
        case State::Failed:    return "The import failed";
        // What the next import of the file does, as the stop left it (QA
        // pass 44: a stopped re-import said it resumed, and started over).
        case State::Cancelled:
            if (f.leaves == ModelImporter::Leaves::NotPlanned || indexOf(f.stopped) < indexOf(State::Exporting))
                return "Stopped.";
            if (f.leaves == ModelImporter::Leaves::Resumed) return "Stopped. Importing the same file again resumes.";
            return f.replaces ? "Stopped. The model is kept as it was; importing the file again starts over."
                              : "Stopped. Importing the file again starts over.";
        default:               return {};
    }
}

}  // namespace import_view
