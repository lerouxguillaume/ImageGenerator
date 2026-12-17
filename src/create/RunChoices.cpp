#include "RunChoices.hpp"

#include "../gallery/OutputGallery.hpp"
#include "../job/GenerationJobBuilder.hpp"
#include "../sheet/SheetLayout.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <system_error>

namespace create {
namespace {

// The prototype's sliders, but for their low ends (4 steps, guidance 1 there):
// a few-step model runs at 1.
constexpr slider::Range kSteps{1.0, 60.0, 1.0, true};
constexpr slider::Range kGuidance{1.0, 15.0, 0.5};

}  // namespace

std::string shownAfter(const std::string& outputPath, const Run& run) {
    if (run.sheet) {
        const std::string sheet = sheet::batchSheetPath(outputPath);
        std::error_code   ec;
        if (std::filesystem::is_regular_file(std::filesystem::path(sheet), ec)) return sheet;
    }
    return gallery::lastWrittenBatchImage(outputPath, run.images);
}

std::string RunChoices::imagesFixed() const {
    return seed_ ? std::string("The seed is locked: one image.") : std::string();
}

bool RunChoices::setImages(int images) {
    if (seed_ || images < 1) return false;
    images_ = std::min(images, kMaxImages);
    return true;
}

bool RunChoices::setSeed(std::string_view typed) {
    while (!typed.empty() && (typed.front() == ' ' || typed.front() == '\t')) typed.remove_prefix(1);
    while (!typed.empty() && (typed.back() == ' ' || typed.back() == '\t')) typed.remove_suffix(1);
    if (typed.empty()) {
        seed_.reset();
        return true;
    }
    std::int64_t seed = 0;
    const char* const end = typed.data() + typed.size();
    const auto [stop, error] = std::from_chars(typed.data(), end, seed);
    // Past it a run's own sums (the image's number, the streams of its passes)
    // would leave the numbers there are: sd::seedFromEntropy draws below it too.
    constexpr std::int64_t kMost = (std::int64_t{1} << 62) - 1;
    if (error != std::errc{} || stop != end || seed < 0 || seed > kMost) return false;
    seed_ = seed;
    return true;
}

void RunChoices::setModel(const models::Entry* model, const AppConfig& settings) {
    if (!model) return;
    chosen_      = imagesize::fitFamily(chosen_, model->type, family_);
    if (given_.size) {
        given_.size = imagesize::fitFamily(*given_.size, model->type, family_);
        if (imagesize::namedIndex(*given_.size, model->type) >= 0) {
            chosen_ = *given_.size;
            given_.size.reset();
        }
    }
    family_      = model->type;
    anySize_     = model->capabilities.hiresCapable;
    capable_     = jobbuilder::capableOf(model->capabilities);
    model_       = model->id;
    ownSteps_    = std::clamp(settings.stepsFor(model->id), 1, jobbuilder::kMaxSteps);
    ownGuidance_ = std::clamp(settings.guidanceFor(model->id), 0.0f, jobbuilder::kMaxCfg);
}

imagesize::Size RunChoices::size() const {
    if (!source_) return anySize_ ? given_.size.value_or(chosen_) : imagesize::native(family_);
    imagesize::SizeInput in;
    in.family  = family_;
    in.own     = imagesize::native(family_);
    in.capable = capable_;
    in.edit    = true;
    in.source  = *source_;
    in.extend  = extend_;
    return imagesize::runSize(in).size;
}

int RunChoices::sizeIndex() const { return imagesize::namedIndex(size(), family_); }

std::string RunChoices::sizeFixed() const {
    if (!anySize_) return "This model has one size.";
    if (!source_) return {};
    return extend_.any() ? "The size of the image it starts from, with what is added."
                         : "The size of the image it starts from.";
}

bool RunChoices::setSize(std::string_view name) {
    if (!sizeFixed().empty()) return false;
    for (const imagesize::NamedSize& named : imagesize::named(family_)) {
        if (name != named.name) continue;
        chosen_ = named.size;
        given_.size.reset();
        return true;
    }
    return false;
}

void RunChoices::open(const Opened& image) {
    if (image.size) chosen_ = *image.size;
    given_       = image.given;
    seed_        = image.seed;
    Tuned& tuned = tuned_[model_];
    tuned.steps = tuned.stepsGiven = image.steps;
    tuned.guidance = tuned.guidanceGiven = image.guidance;
    tuned.sharpens = image.sharpens;
}

Given RunChoices::given() const {
    Given out = given_;
    if (!sizeFixed().empty()) {
        out.size.reset();
        out.pass.reset();
    }
    return out;
}

Given RunChoices::givenToRun() const {
    Given out = given();
    out.size.reset();
    return out;
}

int RunChoices::steps() const {
    const auto tuned = tuned_.find(model_);
    return tuned != tuned_.end() ? tuned->second.steps.value_or(ownSteps_) : ownSteps_;
}

float RunChoices::guidance() const {
    const auto tuned = tuned_.find(model_);
    return tuned != tuned_.end() ? tuned->second.guidance.value_or(ownGuidance_) : ownGuidance_;
}

void RunChoices::setSteps(double steps) {
    if (!std::isfinite(steps)) return;
    const slider::Range range = stepsRange();
    tuned_[model_].steps = static_cast<int>(std::lround(std::clamp(steps, range.min, range.max)));
}

void RunChoices::setGuidance(double guidance) {
    if (!std::isfinite(guidance)) return;
    const slider::Range range = guidanceRange();
    tuned_[model_].guidance = static_cast<float>(std::clamp(guidance, range.min, range.max));
}

bool RunChoices::sharpens() const {
    const auto tuned = tuned_.find(model_);
    return sharpenFixed().empty() && tuned != tuned_.end() && tuned->second.sharpens;
}

bool RunChoices::setSharpens(bool sharpens) {
    if (!sharpenFixed().empty()) return false;
    tuned_[model_].sharpens = sharpens;
    if (sharpens) given_.pass.reset();
    return true;
}

slider::Range RunChoices::stepsRange() const {
    slider::Range range = kSteps;
    range.max = std::max(range.max, static_cast<double>(ownSteps_));
    if (const auto tuned = tuned_.find(model_); tuned != tuned_.end())
        if (const auto given = tuned->second.stepsGiven)
            range.max = std::max(range.max, static_cast<double>(*given));
    return range;
}

slider::Range RunChoices::guidanceRange() const {
    slider::Range range = kGuidance;
    range.min = std::min(range.min, static_cast<double>(ownGuidance_));
    range.max = std::max(range.max, static_cast<double>(ownGuidance_));
    if (const auto tuned = tuned_.find(model_); tuned != tuned_.end())
        if (const auto given = tuned->second.guidanceGiven) {
            range.min = std::min(range.min, static_cast<double>(*given));
            range.max = std::max(range.max, static_cast<double>(*given));
        }
    return range;
}

}  // namespace create
