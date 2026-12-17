#include "PickStep.hpp"

namespace train {

std::size_t pickedRun(const std::vector<RunEntry>& runs, std::string_view asked) {
    if (!asked.empty())
        for (std::size_t i = 0; i < runs.size(); ++i)
            if (runs[i].name == asked && runs[i].files > 0) return i;
    for (std::size_t i = 0; i < runs.size(); ++i)
        if (runs[i].files > 0) return i;
    return kNoRun;
}

std::string whyNotSheet(const SheetFacts& facts) {
    if (!facts.cardHeld.empty()) return facts.cardHeld;
    if (facts.files < 2) return "A sheet needs two files of the training or more.";
    if (!facts.modelThere)
        return facts.modelId.empty() ? "Nothing says which model it was trained on."
                                     : "The model it was trained on (" + facts.modelId + ") is not in the model list.";
    if (facts.sheetGoing) return "Its sheet is being made.";
    if (facts.prompt.find_first_not_of(" \t\r\n") == std::string::npos) return "Write the sheet's prompt first.";
    return {};
}

std::string whyNotUse(const UseFacts& facts) {
    if (facts.training) return "A training is running.";
    if (facts.picked < 0) return "Pick an image first.";
    if (facts.kept != kNoEpoch && static_cast<std::size_t>(facts.picked) == facts.kept)
        return "That file is the one in the LoRA list.";
    // A model kept loaded with the LoRA of that name would go on with the old
    // file's weights (it is known by its path): it is given back first.
    if (facts.jobOnCard) return "A job is running: the file can be put in the LoRA list once it has ended.";
    return {};
}

std::string keptLine(std::string_view name, bool there, std::size_t kept, const std::vector<EpochFile>& epochs) {
    if (!there) return "No LoRA named \"" + std::string(name) + "\" in the LoRA list.";
    if (kept == kNoEpoch || kept >= epochs.size())
        return "The LoRA " + std::string(name) + " in the LoRA list is none of these files.";
    return "In the LoRA list: file " + epochLabel(epochs[kept]) + ".";
}

std::string useAsk(std::string_view name, bool there, std::size_t kept, const EpochFile& picked) {
    if (!there || kept != kNoEpoch) return {};
    return "The LoRA " + std::string(name) + " in the list is none of these files: replace it with file "
         + epochLabel(picked) + "?";
}

std::string usedLine(std::string_view name, const EpochFile& epoch) {
    return std::string(name) + " is now file " + epochLabel(epoch) + " (the LoRA list).";
}

std::string undoneLine(std::string_view name, const EpochFile& epoch) {
    return std::string(name) + " is file " + epochLabel(epoch) + " again.";
}

std::string whyNotTry(bool there, bool modelThere) {
    if (!there) return "It is not in the LoRA list.";
    if (!modelThere) return "The model it was trained on is not in the model list.";
    return {};
}

std::string willLine(const GenerationParams& params, bool createModel) {
    return "The images will be made with " + sheetSettingsLine(params)
         + (createModel ? " (Create's settings)." : " (the model's own steps and guidance).");
}

std::string madeLine(const std::string& settings) {
    return settings.empty() ? std::string() : "These images: " + settings + ".";
}

std::string sheetEndLine(SheetEndKind kind, bool keptEarlier, std::size_t made, std::size_t count,
                         const std::filesystem::path& sheet) {
    if (kind == SheetEndKind::Done) {
        const std::u8string file = sheet.u8string();
        return "The file with all of them side by side is " + std::string(file.begin(), file.end()) + ".";
    }
    if (keptEarlier) return "The sheet made before is shown again: a sheet that ends early does not replace a whole one.";
    if (kind == SheetEndKind::Stopped)
        return std::to_string(made) + " of " + std::to_string(count) + " images were made before the stop.";
    return std::to_string(made) + " of " + std::to_string(count) + " images were made.";
}

} // namespace train
