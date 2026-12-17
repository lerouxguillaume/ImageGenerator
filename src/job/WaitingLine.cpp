#include "WaitingLine.hpp"

#include "GenerationJobBuilder.hpp"

#include <algorithm>
#include <filesystem>
#include <utility>

namespace jobs {

const std::string& outputOf(const AnyJob& job) {
    if (const auto* upscale = std::get_if<UpscaleJob>(&job)) return upscale->outputPath;
    if (const auto* detail = std::get_if<DetailJob>(&job)) return detail->request.outputPath;
    if (const auto* sharpen = std::get_if<SharpenJob>(&job)) return sharpen->request.outputPath;
    if (const auto* recolour = std::get_if<recolour::Request>(&job)) return recolour->outputPath;
    if (const auto* sheet = std::get_if<SheetJob>(&job)) return sheet->outputPath;
    if (const auto* epochs = std::get_if<train::EpochSheetJob>(&job)) return epochs->outputPath;
    return std::get<GenerationJob>(job).outputPath;
}

std::string sourceOf(const AnyJob& job) {
    if (const auto* upscale = std::get_if<UpscaleJob>(&job)) return upscale->sourcePath;
    if (const auto* detail = std::get_if<DetailJob>(&job)) return detail->request.sourcePath;
    if (const auto* sharpen = std::get_if<SharpenJob>(&job)) return sharpen->request.sourcePath;
    if (const auto* recolour = std::get_if<recolour::Request>(&job)) return recolour->sourcePath;
    if (std::holds_alternative<SheetJob>(job) || std::holds_alternative<train::EpochSheetJob>(job)) return {};
    return std::get<GenerationJob>(job).params.initImagePath;
}

// A generation that gives its source more room.
static bool extends(const AnyJob& job) {
    const auto* generation = std::get_if<GenerationJob>(&job);
    return generation && generation->params.extend.any();
}

std::string doingOf(const AnyJob& job) {
    if (const auto* upscale = std::get_if<UpscaleJob>(&job)) return "Upscale ×" + std::to_string(upscale->scale);
    if (std::holds_alternative<SharpenJob>(job)) return "Sharpen detail";
    if (std::holds_alternative<DetailJob>(job)) return "Fix faces";
    if (std::holds_alternative<recolour::Request>(job)) return "Recolour";
    if (std::holds_alternative<SheetJob>(job)) return "Sheet";
    if (const auto* epochs = std::get_if<train::EpochSheetJob>(&job)) return "Sheet of " + epochs->name;
    if (extends(job)) return "Extending";
    return sourceOf(job).empty() ? "Generating" : "Redrawing";
}

std::string failedTitleOf(const AnyJob& job) {
    if (std::holds_alternative<UpscaleJob>(job)) return "Upscale failed";
    if (std::holds_alternative<SharpenJob>(job)) return "Not sharpened";
    if (std::holds_alternative<DetailJob>(job)) return "Faces not fixed";
    if (std::holds_alternative<recolour::Request>(job)) return "Not recoloured";
    if (std::holds_alternative<SheetJob>(job) || std::holds_alternative<train::EpochSheetJob>(job))
        return "Sheet not made";
    if (extends(job)) return "Not extended";
    return sourceOf(job).empty() ? "Generation failed" : "Redraw failed";
}

int WaitingLine::add(Waiting request) {
    request.id = ++lastId_;
    entries_.push_back(std::move(request));
    return lastId_;
}

std::optional<Waiting> WaitingLine::next() {
    return entries_.empty() ? std::nullopt : remove(entries_.front().id);
}

std::optional<Waiting> WaitingLine::remove(int id) {
    const auto at = std::find_if(entries_.begin(), entries_.end(), [id](const Waiting& w) { return w.id == id; });
    if (at == entries_.end()) return std::nullopt;
    std::optional<Waiting> out(std::move(*at));
    entries_.erase(at);
    return out;
}

std::vector<Waiting> WaitingLine::clear() { return std::exchange(entries_, {}); }

std::string waitingTitle(const jobbuilder::Request& request) {
    std::string out;
    const auto  add = [&out](const std::string& words) {
        if (words.empty()) return;
        if (!out.empty()) out += ", ";
        out += words;
    };
    if (request.typedPrompt.subject) add(request.typedPrompt.subject->value);
    for (const Token& token : request.typedPrompt.positive) add(token.value);
    // An image whose data has only the string its text encoder got.
    if (out.empty() && request.givenPrompt) out = *request.givenPrompt;
    std::replace(out.begin(), out.end(), '\n', ' ');
    return out.empty() ? "No prompt" : out;
}

std::string waitingNote(const std::string& modelName, const GenerationParams& params) {
    std::string out = modelName;
    if (params.width > 0 && params.height > 0)
        out += " · " + std::to_string(params.width) + " x " + std::to_string(params.height);
    if (!params.initImagePath.empty())
        out += " · from " + std::filesystem::path(params.initImagePath).filename().string();
    if (params.numImages > 1) out += " · " + std::to_string(params.numImages) + " images";
    return out;
}

}  // namespace jobs
