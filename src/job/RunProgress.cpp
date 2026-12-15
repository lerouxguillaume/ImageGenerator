#include "RunProgress.hpp"

#include <algorithm>
#include <cmath>

namespace jobs {
namespace {

constexpr int kStepsToGoBy = 2;

double secondsBetween(RunProgress::Clock::time_point from, RunProgress::Clock::time_point to) {
    return std::max(0.0, std::chrono::duration<double>(to - from).count());
}

}  // namespace

void RunProgress::begin(int images, int steps) {
    *this   = RunProgress{};
    images_ = std::max(images, 1);
    steps_  = std::max(steps, 0);
}

void RunProgress::expect(int images, int steps) {
    images_ = std::max(images, 1);
    steps  = std::max(steps, 0);
    if (steps == steps_) return;
    // Another thing is counted from here (the steps after the tiles of an
    // upscaler): its pace is its own.
    steps_        = steps;
    step_         = 0;
    timedSeconds_ = 0.0;
    timedSteps_   = 0;
}

void RunProgress::report(int image, int step, GenerationStage stage, Clock::time_point now) {
    stage_ = stage;
    now_   = now;
    image  = std::clamp(image, 1, images_);
    step   = std::clamp(step, 0, steps_);
    if (image != image_) {
        // The step of the image before, not written over yet.
        if (step >= step_) step = 0;
        // What is left of the image before, then its end, up to here.
        const double pace  = timedSteps_ > 0 ? timedSeconds_ / timedSteps_ : 0.0;
        const double steps = pace * (steps_ - step_ + step);
        if (step_ > 0) {
            endSeconds_ += std::max(0.0, secondsBetween(stepAt_, now) - steps);
            ++timedEnds_;
        }
        image_  = image;
        step_   = step;
        stepAt_ = now;
        return;
    }
    if (step == step_) return;
    if (step > step_ && step_ > 0) {
        timedSeconds_ += secondsBetween(stepAt_, now);
        timedSteps_ += step - step_;
    }
    step_   = step;
    stepAt_ = now;
}

double RunProgress::share() const {
    // The stage, like the step, can be the image's before.
    const bool between = stage_ == GenerationStage::DecodingImage && (image_ < images_ || (image_ > 1 && step_ == 0));
    const bool counted = stage_ == GenerationStage::Denoising || stage_ == GenerationStage::HiresDenoising
                         || stage_ == GenerationStage::Upscaling;
    if (steps_ <= 0 || (!counted && !between)) return -1.0;
    return (static_cast<double>(image_ - 1) * steps_ + step_) / (static_cast<double>(images_) * steps_);
}

std::optional<double> RunProgress::secondsLeft() const {
    if (timedSteps_ < kStepsToGoBy) return std::nullopt;
    const double pace = timedSeconds_ / timedSteps_;
    const double end  = timedEnds_ > 0 ? endSeconds_ / timedEnds_ : 0.0;
    const int    more = images_ - image_;
    const double left = pace * (steps_ - step_) + end + more * (pace * steps_ + end) - secondsBetween(stepAt_, now_);
    if (left <= 0.0) return std::nullopt;
    return left;
}

std::string shortDuration(double seconds) {
    if (seconds <= 59.0) return std::to_string(std::max(1L, std::lround(std::ceil(seconds)))) + " s";
    const long minutes = std::lround(std::ceil(seconds / 60.0));
    if (minutes < 60) return std::to_string(minutes) + " min";
    const long over = minutes % 60;
    return std::to_string(minutes / 60) + " h" + (over ? " " + std::to_string(over) + " min" : "");
}

}  // namespace jobs
