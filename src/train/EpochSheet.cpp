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
#include <fstream>

#include <nlohmann/json.hpp>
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

std::string safetensorsHeaderText(const fs::path& file) {
    constexpr std::uint64_t kMaxHeader = 100ull * 1024 * 1024;
    std::ifstream f(file, std::ios::binary);
    if (!f) return {};
    unsigned char lengthBytes[8] = {};
    f.read(reinterpret_cast<char*>(lengthBytes), 8);
    if (!f) return {};
    std::uint64_t length = 0;   // little-endian, whatever the machine
    for (int i = 7; i >= 0; --i) length = (length << 8) | lengthBytes[i];
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(file, ec);
    if (ec || length == 0 || length > kMaxHeader || length > size - 8u) return {};
    std::string text(static_cast<std::size_t>(length), '\0');
    f.read(text.data(), static_cast<std::streamsize>(length));
    return f ? text : std::string();
}

std::map<std::string, std::string> safetensorsMetadata(const fs::path& file) {
    std::map<std::string, std::string> out;
    const std::string text = safetensorsHeaderText(file);
    if (text.empty()) return out;
    const auto header = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
    if (header.is_discarded() || !header.is_object()) return out;
    const auto meta = header.find("__metadata__");
    if (meta == header.end() || !meta->is_object()) return out;
    for (const auto& [key, value] : meta->items())
        if (value.is_string()) out[key] = value.get<std::string>();
    return out;
}

std::string triggerWordOf(const fs::path& loraFile) {
    const auto meta = safetensorsMetadata(loraFile);
    const auto word = meta.find("imagegen.trigger_word");
    return word == meta.end() ? std::string() : word->second;
}

std::size_t keptEpoch(const fs::path& loraDir, std::string_view name, const std::vector<EpochFile>& epochs) {
    const fs::path  kept = loraFile(loraDir, name);
    std::error_code ec;
    const std::uintmax_t size = fs::file_size(kept, ec);
    if (ec) return kNoEpoch;
    const std::string header = safetensorsHeaderText(kept);
    if (header.empty()) return kNoEpoch;
    // The last first: it is the one a training leaves there.
    for (std::size_t i = epochs.size(); i-- > 0;) {
        std::error_code sizeEc;
        if (fs::file_size(epochs[i].file, sizeEc) != size || sizeEc) continue;
        if (safetensorsHeaderText(epochs[i].file) == header) return i;
    }
    return kNoEpoch;
}

std::string keepEpoch(const fs::path& loraDir, std::string_view name, const EpochFile& epoch) {
    std::error_code ec;
    if (!fs::is_regular_file(epoch.file, ec)) return "the file is no longer there: " + epoch.file.string();
    const fs::path result  = loraFile(loraDir, name);
    fs::path       partial = result;
    partial += ".partial";
    fs::copy_file(epoch.file, partial, fs::copy_options::overwrite_existing, ec);
    if (!ec) fs::rename(partial, result, ec);
    if (ec) {
        const std::string why = ec.message();
        std::error_code ignored;
        fs::remove(partial, ignored);
        return why;
    }
    return {};
}

std::string withTriggerWord(const std::string& text, std::string_view word) {
    while (!word.empty() && (word.front() == ' ' || word.front() == '\t')) word.remove_prefix(1);
    while (!word.empty() && (word.back() == ' ' || word.back() == '\t')) word.remove_suffix(1);
    if (word.empty() || text.find(word) != std::string::npos) return text;
    const bool blank = text.find_first_not_of(" \t\r\n") == std::string::npos;
    return blank ? std::string(word) : std::string(word) + ", " + text;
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

std::string madeSettingsLine(const gallery::GenerationRecord& record) {
    const Sampler       sampler  = sd::samplerFromId(record.sampler).value_or(Sampler::DpmPp2M);
    const NoiseSchedule schedule = sd::scheduleFromId(record.schedule).value_or(NoiseSchedule::Karras);
    return std::to_string(record.steps) + (record.steps == 1 ? " step" : " steps") + ", guidance "
         + guidanceText(record.cfg) + ", " + sd::samplerLabel(sampler, schedule) + ", "
         + std::to_string(record.width) + " x " + std::to_string(record.height) + ", seed "
         + std::to_string(record.seed);
}

std::string madeSettingsLine(const fs::path& image) {
    try {
        const std::optional<gallery::GenerationRecord> record = gallery::readRecord(image);
        return record ? madeSettingsLine(*record) : std::string();
    } catch (const std::exception&) {
        return {};
    }
}

SheetSeed sheetSeed(const std::string& fieldText, std::int64_t fresh) {
    const jobbuilder::Seed seed = jobbuilder::resolveSeed(/*locked=*/true, fieldText, fresh);
    return {seed.value, seed.drawn};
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
    request.outputPath     = item.making.string();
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
    if (request.sheetMaking.empty()) return false;
    for (const SheetItem& item : request.items)
        if (item.making.empty()) return false;
    if (thread_.joinable()) thread_.join();   // the run before, ended
    {
        std::lock_guard lock(mutex_);
        status_.clear();
        images_.clear();
    }
    current_ = 0;
    step_    = 0;
    stopAsked_   = false;
    keptEarlier_ = false;
    count_   = static_cast<int>(request.items.size());
    state_   = State::Running;
    thread_  = std::jthread([this, request = std::move(request)](const std::stop_token& stop) { run(request, stop); });
    return true;
}

void EpochSheetRunner::cancel() {
    if (!thread_.joinable()) return;
    if (isRunning()) stopAsked_ = true;
    thread_.request_stop();
}

std::string EpochSheetRunner::status() const {
    std::lock_guard lock(mutex_);
    return status_;
}

fs::path sheetMakingImageFile(const fs::path& loraDir, std::string_view name, const EpochFile& epoch) {
    fs::path image = epoch.file.stem();
    image += ".png";
    return epochsFolder(loraDir, name) / "sheet.new" / image;
}

fs::path sheetMakingFile(const fs::path& loraDir, std::string_view name) {
    return epochsFolder(loraDir, name) / "sheet.new" / pathOfUtf8(std::string(name) + "_sheet.png");
}

bool sheetExists(const fs::path& loraDir, std::string_view name) {
    std::error_code ec;
    if (fs::is_regular_file(sheetFile(loraDir, name), ec)) return true;
    for (const char* sub : {"sheet", "sheet.new"}) {
        const fs::path folder = epochsFolder(loraDir, name) / sub;
        for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code is;
            if (it->is_regular_file(is) && it->path().extension() == ".png") return true;
        }
    }
    return false;
}

int removeSheet(const fs::path& loraDir, std::string_view name) {
    int             removed = 0;
    std::error_code ec;
    for (const char* sub : {"sheet", "sheet.new"}) {
        const fs::path folder = epochsFolder(loraDir, name) / sub;
        std::vector<fs::path> images;
        for (fs::directory_iterator it(folder, ec), end; !ec && it != end; it.increment(ec)) {
            std::error_code is;
            if (it->is_regular_file(is) && it->path().extension() == ".png") images.push_back(it->path());
        }
        for (const fs::path& image : images)
            if (fs::remove(image, ec)) ++removed;
        fs::remove(folder, ec);   // only when empty
    }
    if (fs::remove(sheetFile(loraDir, name), ec)) ++removed;
    return removed;
}

SheetRequest sheetRequest(const fs::path& loraDir, std::string_view name, const std::vector<EpochFile>& epochs) {
    SheetRequest request;
    for (const EpochFile& epoch : epochs)
        request.items.push_back({epoch, sheetImageFile(loraDir, name, epoch), sheetMakingImageFile(loraDir, name, epoch)});
    request.sheet       = sheetFile(loraDir, name);
    request.sheetMaking = sheetMakingFile(loraDir, name);
    return request;
}

bool sheetIsWhole(const SheetRequest& request) {
    std::error_code ec;
    if (request.items.empty() || !fs::is_regular_file(request.sheet, ec)) return false;
    for (const SheetItem& item : request.items) {
        if (!fs::is_regular_file(item.image, ec)) return false;
        const fs::file_time_type image = fs::last_write_time(item.image, ec);
        if (ec) return false;
        const fs::file_time_type lora = fs::last_write_time(item.epoch.file, ec);
        if (ec || image < lora) return false;
    }
    return true;
}

namespace {

// `from` put at `to`: renamed, or copied when it cannot be (a file still open
// for reading on Windows). Returns what went wrong, or an empty text.
std::string moveFile(const fs::path& from, const fs::path& to) {
    std::error_code ec;
    fs::create_directories(to.parent_path(), ec);
    fs::rename(from, to, ec);
    if (!ec) return {};
    fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec);
    if (ec) return utf8Of(to) + ": " + ec.message();
    fs::remove(from, ec);   // left behind when still open: the next sheet removes it
    return {};
}

} // namespace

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

    // What a run that was killed left where a sheet is made.
    const auto clearMaking = [&request] {
        std::error_code ec;
        for (const SheetItem& item : request.items) fs::remove(item.making, ec);
        fs::remove(request.sheetMaking, ec);
        fs::remove(request.sheetMaking.parent_path(), ec);   // the folder, when nothing else is in it
    };
    clearMaking();
    // Read before the first image: what this run does not replace when it
    // ends early.
    const bool whole = sheetIsWhole(request);

    // The first `made` images, and the sheet when it was written, put in the
    // place of what a sheet before left there: all of it goes, so that no mix
    // of two prompts is left. Returns what went wrong, or an empty text.
    const auto place = [&](std::size_t made, bool withSheet) {
        std::error_code ec;
        for (const SheetItem& item : request.items) fs::remove(item.image, ec);
        fs::remove(request.sheet, ec);
        std::string error;
        std::vector<fs::path> placed;
        for (std::size_t i = 0; i < made && error.empty(); ++i) {
            error = moveFile(request.items[i].making, request.items[i].image);
            if (error.empty()) placed.push_back(request.items[i].image);
        }
        if (error.empty() && withSheet) error = moveFile(request.sheetMaking, request.sheet);
        clearMaking();
        std::lock_guard lock(mutex_);
        images_ = std::move(placed);
        return error;
    };
    // A run that ends before its last image: a whole sheet made before stays
    // and this run's images go; without one, they take the place.
    const auto endEarly = [&](std::size_t made) {
        if (!whole) return place(made, false);
        clearMaking();
        keptEarlier_ = true;
        std::lock_guard lock(mutex_);
        images_.clear();
        return std::string();
    };

    std::vector<std::string> made;
    for (std::size_t i = 0; i < request.items.size(); ++i) {
        if (stop.stop_requested()) { endEarly(made.size()); state_ = State::Cancelled; return; }
        const SheetItem& item = request.items[i];
        current_ = static_cast<int>(i) + 1;
        step_    = 0;

        std::error_code ec;
        fs::create_directories(item.making.parent_path(), ec);

        std::string error;
        try {
            error = makeImage_(item, stop, step_);
        } catch (const std::exception& e) {
            error = e.what();
        }
        if (stop.stop_requested()) { endEarly(made.size()); state_ = State::Cancelled; return; }
        std::error_code there;
        if (error.empty() && !fs::is_regular_file(item.making, there)) error = "no image was written";
        if (!error.empty()) {
            endEarly(made.size());
            fail("Image " + epochLabel(item.epoch) + " could not be made: " + error);
            return;
        }
        made.push_back(item.making.string());
        std::lock_guard lock(mutex_);
        images_.push_back(item.making);
    }

    // Every image is made: from here the sheet before is replaced, also when
    // the file with all of them cannot be written.
    std::string sheetError;
    try {
        writeSheet_(made, request.sheetMaking.string());
    } catch (const std::exception& e) {
        sheetError = e.what();
    }
    const std::string placeError = place(made.size(), sheetError.empty());
    if (!placeError.empty()) {
        fail("The images are made, but could not be put in their place: " + placeError);
        return;
    }
    if (!sheetError.empty()) {
        fail("The images are made, but the sheet could not be written: " + sheetError);
        return;
    }
    state_ = State::Done;
}

} // namespace train
