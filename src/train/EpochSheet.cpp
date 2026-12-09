#include "EpochSheet.hpp"

#include "TrainRun.hpp"
#include "../controllers/GenerationJobBuilder.hpp"
#include "../prompt/PromptBoosters.hpp"
#include "../prompt/PromptCompiler.hpp"
#include "../prompt/PromptParser.hpp"
#include "../sd/SdSampler.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <system_error>
#include <utility>

namespace train {

namespace fs = std::filesystem;

namespace {

fs::path    pathOfUtf8(std::string_view s) { return fs::path(std::u8string(s.begin(), s.end())); }
std::string utf8Of(const fs::path& p) {
    const std::u8string u = p.u8string();
    return {u.begin(), u.end()};
}

// "5", "5.5", "7.25": a guidance as the window shows it.
std::string guidanceText(float value) {
    char buffer[32];
    const float rounded = std::round(value * 100.f) / 100.f;
    const auto [end, ec] = std::to_chars(buffer, buffer + sizeof(buffer), rounded, std::chars_format::fixed);
    return ec == std::errc{} ? std::string(buffer, end) : std::to_string(rounded);
}

} // namespace

std::vector<EpochFile> epochFiles(const fs::path& loraDir, std::string_view name) {
    std::vector<EpochFile> out;
    if (name.empty()) return out;
    const fs::path    folder = epochsFolder(loraDir, name);
    const std::string prefix = std::string(name) + "-";
    constexpr std::string_view kExt = ".safetensors";

    std::vector<std::pair<int, fs::path>> numbered;
    std::error_code ec;
    for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code fileEc;
        if (!it->is_regular_file(fileEc)) continue;
        const std::string file = utf8Of(it->path().filename());
        if (file.size() <= prefix.size() + kExt.size() || !file.starts_with(prefix) || !file.ends_with(kExt))
            continue;
        const std::string_view digits(file.data() + prefix.size(), file.size() - prefix.size() - kExt.size());
        int number = 0;
        const auto [parsed, err] = std::from_chars(digits.data(), digits.data() + digits.size(), number);
        if (err != std::errc{} || parsed != digits.data() + digits.size() || number <= 0) continue;
        numbered.emplace_back(number, it->path());
    }
    std::sort(numbered.begin(), numbered.end());
    for (auto& [number, file] : numbered) out.push_back({0, 0, std::move(file)});

    const fs::path last = runOutputFile(loraDir, name);
    std::error_code lastEc;
    if (fs::is_regular_file(last, lastEc)) out.push_back({0, 0, last});

    const int of = static_cast<int>(out.size());
    for (int i = 0; i < of; ++i) {
        out[static_cast<std::size_t>(i)].number = i + 1;
        out[static_cast<std::size_t>(i)].of     = of;
    }
    return out;
}

std::string epochLabel(const EpochFile& epoch) {
    return std::to_string(epoch.number) + " of " + std::to_string(epoch.of)
         + (epoch.number == epoch.of && epoch.of > 1 ? " (the last)" : "");
}

fs::path sheetImageFile(const fs::path& loraDir, std::string_view name, const EpochFile& epoch) {
    fs::path image = epoch.file.stem();
    image += ".png";
    return epochsFolder(loraDir, name) / "sheet" / image;
}

fs::path sheetFile(const fs::path& loraDir, std::string_view name) {
    return epochsFolder(loraDir, name) / pathOfUtf8(std::string(name) + "_sheet.png");
}

std::string proposedSheetPrompt(std::string_view trigger) {
    // Trimmed: the field may hold spaces around the word.
    while (!trigger.empty() && (trigger.front() == ' ' || trigger.front() == '\t')) trigger.remove_prefix(1);
    while (!trigger.empty() && (trigger.back() == ' ' || trigger.back() == '\t')) trigger.remove_suffix(1);
    constexpr std::string_view kScene = "standing, looking at viewer, simple background";
    return trigger.empty() ? std::string(kScene) : std::string(trigger) + ", " + std::string(kScene);
}

GenerationParams sheetParams(const SheetBasis& basis, std::int64_t seed) {
    // Only what is named here comes from the screen: a new setting of the
    // Generate screen does not reach the sheet by itself.
    GenerationParams p;
    p.sampler               = basis.panel.sampler;
    p.schedule              = basis.panel.schedule;
    p.negativeGuidanceScale = basis.panel.negativeGuidanceScale;
    p.cfgRescale            = basis.panel.cfgRescale;
    if (basis.sameModel) {
        p.numSteps      = basis.panel.numSteps;
        p.guidanceScale = basis.panel.guidanceScale;
    } else {
        const ModelDefaults* d = basis.defaults;
        p.numSteps      = d && d->numSteps > 0 ? d->numSteps : basis.globalSteps;
        p.guidanceScale = d && d->guidanceScale > 0.f ? d->guidanceScale : basis.globalGuidance;
    }
    if (basis.sameModel || basis.panelSdxl) {
        p.width  = basis.panel.width;
        p.height = basis.panel.height;
    }
    p.numImages = 1;
    p.seed      = seed;
    return p;
}

std::string sheetSettingsLine(const GenerationParams& params) {
    const std::string size = params.width > 0 && params.height > 0
        ? std::to_string(params.width) + " x " + std::to_string(params.height)
        : std::string("the model's own size");
    return std::to_string(params.numSteps) + (params.numSteps == 1 ? " step" : " steps") + ", guidance "
         + guidanceText(params.guidanceScale) + ", " + sd::samplerLabel(params.sampler, params.schedule) + ", " + size;
}

GenerationJob sheetJob(const SheetAsk& ask, const SheetItem& item) {
    const ModelDefaults* defaults = ask.basis.defaults;
    const std::string negative = ask.basis.sameModel ? ask.basis.negative
                               : defaults ? defaults->negativePrompt : std::string();
    const Prompt typed   = PromptParser::parse(ask.prompt, negative);
    Prompt       boosted = typed;
    if (defaults) injectBoosters(boosted, defaults->qualityBoosters);

    jobbuilder::Request request;
    request.prompt         = PromptCompiler::compile(boosted, ModelType::SDXL);
    request.negativePrompt = PromptCompiler::compileNegative(typed);
    request.typedPrompt    = typed;
    request.outputPath     = item.image.string();
    request.modelDir       = ask.model.onnxPath.string();
    request.modelId        = ask.model.id;
    request.modelName      = ask.model.name.empty() ? ask.model.id : ask.model.name;
    request.modelType      = ModelType::SDXL;
    request.capabilities   = ask.model.capabilities;
    request.panel          = sheetParams(ask.basis, ask.seed);
    request.seedLocked     = true;
    request.seedText       = std::to_string(ask.seed);
    request.freshSeed      = ask.seed;
    request.loras          = {LoraEntry{item.epoch.file.string(), 1.0f}};
    return jobbuilder::build(request).job;
}

// ── The runner ───────────────────────────────────────────────────────────────

EpochSheetRunner::EpochSheetRunner(SheetImageMaker makeImage, SheetWriter writeSheet)
    : makeImage_(std::move(makeImage)), writeSheet_(std::move(writeSheet)) {}

EpochSheetRunner::~EpochSheetRunner() {
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
}

bool EpochSheetRunner::start(SheetRequest request) {
    if (isRunning() || request.items.size() < 2 || !makeImage_ || !writeSheet_) return false;
    if (thread_.joinable()) thread_.join();   // the run before, ended
    {
        std::lock_guard lock(mutex_);
        status_.clear();
        images_.clear();
    }
    current_ = 0;
    step_    = 0;
    count_   = static_cast<int>(request.items.size());
    state_   = State::Running;
    thread_  = std::jthread([this, request = std::move(request)](const std::stop_token& stop) { run(request, stop); });
    return true;
}

void EpochSheetRunner::cancel() {
    if (thread_.joinable()) thread_.request_stop();
}

std::string EpochSheetRunner::status() const {
    std::lock_guard lock(mutex_);
    return status_;
}

std::vector<fs::path> EpochSheetRunner::images() const {
    std::lock_guard lock(mutex_);
    return images_;
}

void EpochSheetRunner::run(const SheetRequest& request, const std::stop_token& stop) {
    const auto fail = [this](const std::string& text) {
        {
            std::lock_guard lock(mutex_);
            status_ = text;
        }
        state_ = State::Failed;
    };

    // What a sheet made before left is not this one's: its images and its
    // file go first, so that a run that stops half-way leaves no mix of two
    // prompts behind.
    {
        std::error_code ec;
        for (const SheetItem& item : request.items) fs::remove(item.image, ec);
        fs::remove(request.sheet, ec);
    }

    std::vector<std::string> made;
    for (std::size_t i = 0; i < request.items.size(); ++i) {
        if (stop.stop_requested()) { state_ = State::Cancelled; return; }
        const SheetItem& item = request.items[i];
        current_ = static_cast<int>(i) + 1;
        step_    = 0;

        std::error_code ec;
        fs::create_directories(item.image.parent_path(), ec);

        std::string error;
        try {
            error = makeImage_(item, stop, step_);
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (stop.stop_requested()) { state_ = State::Cancelled; return; }
        std::error_code there;
        if (error.empty() && !fs::is_regular_file(item.image, there)) error = "no image was written";
        if (!error.empty()) {
            fail("Image " + epochLabel(item.epoch) + " could not be made: " + error);
            return;
        }
        made.push_back(item.image.string());
        std::lock_guard lock(mutex_);
        images_.push_back(item.image);
    }

    try {
        writeSheet_(made, request.sheet.string());
    } catch (const std::exception& e) {
        fail(std::string("The images are made, but the sheet could not be written: ") + e.what());
        return;
    }
    state_ = State::Done;
}

} // namespace train
