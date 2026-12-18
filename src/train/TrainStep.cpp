#include "TrainStep.hpp"
#include "TrainScreen.hpp"

#include <algorithm>
#include <charconv>
#include <cstdio>

namespace train {

namespace {

std::string trimmed(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == std::string_view::npos) return {};
    const auto last = text.find_last_not_of(" \t\r\n");
    return std::string(text.substr(first, last - first + 1));
}

std::string gbOf(std::int64_t mb) {
    char text[32];
    std::snprintf(text, sizeof text, "%.1f GB", static_cast<double>(mb) / 1024.0);
    return text;
}

}  // namespace

// ── The fields ───────────────────────────────────────────────────────────────

Form firstForm(const std::string& freeName, const std::optional<RunRecord>& last) {
    Form form;
    form.name = freeName;
    if (last) {
        form.trigger = last->trigger;
        if (last->preset == "outfit") form.preset = Preset::OutfitOrObject;
        form.modelId = last->modelId;
    }
    form.length = std::to_string(numbersOf(form.preset).steps);
    return form;
}

std::string nameAfterRun(const Form& form, const std::string& ran, const std::string& freeName) {
    return form.name == ran && !freeName.empty() ? freeName : form.name;
}

std::optional<int> stepsTyped(std::string_view typed) {
    const std::string text = trimmed(typed);
    if (text.empty()) return 0;
    // "2,300" as the app writes it.
    std::string digits;
    for (const char c : text)
        if (c != ',') digits.push_back(c);
    int value = 0;
    const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), value);
    if (error != std::errc() || end != digits.data() + digits.size() || value < 1 || value > kMaxSteps)
        return std::nullopt;
    return value;
}

std::string lengthRefusal(std::string_view typed) {
    if (stepsTyped(typed)) return {};
    return "The length is a number of steps, from 1 to " + groupedNumber(kMaxSteps) + ".";
}

Settings settingsOf(const Form& form) {
    Settings settings;
    settings.name    = trimmed(form.name);
    settings.trigger = trimmed(form.trigger);
    settings.preset  = form.preset;
    settings.steps   = stepsTyped(form.length).value_or(0);
    return settings;
}

std::string modelFor(const std::vector<std::string>& trainable, const std::string& asked,
                     const std::string& create) {
    const auto has = [&trainable](const std::string& id) {
        return !id.empty() && std::find(trainable.begin(), trainable.end(), id) != trainable.end();
    };
    if (has(asked)) return asked;
    if (has(create)) return create;
    return trainable.empty() ? std::string() : trainable.front();
}

// ── Start ────────────────────────────────────────────────────────────────────

std::string whyNotStart(const StartFacts& f) {
    if (f.training) return "A training is running.";
    if (!f.otherTask.empty()) return f.otherTask;
    if (f.jobOnCard) return kCardHeld;
    if (!f.model) return "Import an SDXL model first.";
    if (const std::string why = lengthRefusal(f.length); !why.empty()) return why;
    if (f.checking || !f.report) return "The checks are not done yet.";
    if (!f.report->blockers.empty()) return f.report->blockers.front().text;
    return {};
}

// ── The checks ───────────────────────────────────────────────────────────────

CheckRow rowOf(CheckMark mark, const std::string& text) {
    CheckRow row;
    row.mark = mark;
    const auto colon = text.find(": ");
    if (colon == std::string::npos) {
        row.line = text;
        return row;
    }
    row.line   = text.substr(0, colon);
    row.detail = text.substr(colon + 2);
    return row;
}

std::vector<CheckRow> checkRows(const CheckInput& in, const CheckReport& report, bool cardHeld) {
    std::vector<CheckRow> rows;
    // The said ones, and the four that are fine at most.
    rows.reserve(report.blockers.size() + report.warnings.size() + 4);
    for (const Message& m : report.blockers) rows.push_back(rowOf(CheckMark::Blocker, m.text));
    for (const Message& m : report.warnings) rows.push_back(rowOf(CheckMark::Warning, m.text));
    const auto said = [&report](std::initializer_list<Finding> findings) {
        return std::any_of(findings.begin(), findings.end(), [&report](Finding f) { return report.has(f); });
    };
    if (!report.images.empty())
        rows.push_back({CheckMark::Fine, usedLine(report, in.dataset.images.size()), {}});
    if (!said({Finding::CheckpointMissing, Finding::CheckpointNotAModel, Finding::CheckpointOtherFamily}))
        rows.push_back({CheckMark::Fine, "The model's original file is there", in.checkpointPath});
    if (!said({Finding::LightPackages}))
        rows.push_back({CheckMark::Fine, "The Python packages for the graphics card are installed", {}});
    if (in.card.detected && !cardHeld && !said({Finding::CardSmall, Finding::CardBusy}))
        rows.push_back({CheckMark::Fine, "The graphics card is free",
                        gbOf(in.card.freeMb()) + " of " + gbOf(in.card.totalMb) + " free"});
    return rows;
}

// ── A run ────────────────────────────────────────────────────────────────────

std::string runLine(RunPhase phase, int step, int total, const std::string& time) {
    switch (phase) {
        case RunPhase::Preparing: return "Preparing the Python packages";
        case RunPhase::Loading:   return "Loading the model";
        case RunPhase::Caching:   return "Encoding the captions and the images";
        case RunPhase::Training:  break;
    }
    if (total <= 0) return "Training";
    std::string line = "Step " + groupedNumber(std::clamp(step, 0, total)) + " of " + groupedNumber(total);
    if (!time.empty()) line += " · " + time;
    return line;
}

double runShare(RunPhase phase, int step, int total) {
    if (phase != RunPhase::Training || total <= 0 || step <= 0) return -1.0;
    return std::min(1.0, static_cast<double>(step) / total);
}

EndWords endWords(RunEnd end, const std::string& name, const std::string& folder, int files,
                  const std::string& reason) {
    switch (end) {
        case RunEnd::Done:
            return {name + " is trained",
                    "It is in the LoRA list for SDXL models; the file of each step of the way is in " + folder + "."};
        case RunEnd::Stopped:
            return {"Training stopped",
                    std::to_string(files) + (files == 1 ? " file was" : " files were")
                        + " written before the stop; they stay in " + folder
                        + ". A LoRA named " + name + " in the list is as it was."};
        case RunEnd::Failed:
            return {"Training failed", reason.empty() ? "The log of the run has the reason: " + folder : reason};
    }
    return {};
}

// ── The earlier trainings ────────────────────────────────────────────────────

bool canRemoveFiles(const RunEntry& run) { return run.inList && run.files > 0; }

std::string deleteAsk(const RunEntry& run) {
    return "Delete " + run.name + (run.inList ? " and its LoRA, " : ", ") + sizeText(run.bytes) + "?";
}

std::string removeFilesAsk(const RunEntry& run) {
    return "Remove its " + std::to_string(run.files) + (run.files == 1 ? " file, " : " files, ")
         + sizeText(run.fileBytes) + "? The LoRA stays.";
}

std::string removedLine(const std::string& name, RunRemoval what, const RemovedRun& removed) {
    std::string line = (what == RunRemoval::Everything ? name + " deleted: " : "The files of " + name + " removed: ")
                     + std::to_string(removed.files) + (removed.files == 1 ? " file, " : " files, ")
                     + sizeText(removed.bytes);
    if (!removed.failed.empty())
        line += "; " + std::to_string(removed.failed.size())
              + (removed.failed.size() == 1 ? " could not be removed (in use, or protected): "
                                            : " could not be removed (in use, or protected), the first: ")
              + removed.failed.front().string();
    else if (what == RunRemoval::Everything && removed.folderLeft)
        line += "; its folder is left: it holds files that are not the training's";
    return line;
}

} // namespace train
