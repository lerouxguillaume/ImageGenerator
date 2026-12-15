#pragma once
// How far a generation is and how long it has left, from what its worker
// reports: the image it is on, the step, the stage. Headless, the clock given
// by the caller: covered by domain_tests. The window asks at each change.
//
// The time left counts all the images of the run. It goes by this run's own
// pace: a step of it, without the first step of each image (the first of a
// run warms the card up), and what is between two images (the decode, the
// file) once an image has ended. Nothing is said before two steps were timed.
#include "../enum/enums.hpp"

#include <chrono>
#include <optional>
#include <string>

namespace jobs {

class RunProgress {
public:
    using Clock = std::chrono::steady_clock;

    // A run of `images` images of `steps` steps starts.
    void begin(int images, int steps);
    // What there is to count, when the run finds it on its way (the tiles of an
    // upscale; the faces to redraw, as images, and the steps of each; the steps
    // of a sharpen after the tiles of its upscaler, timed anew). 0: not known
    // yet.
    void expect(int images, int steps);
    // What the worker says now. Its values are written one by one: an image
    // that has just changed can come with the last step of the one before,
    // which is then not taken.
    void report(int image, int step, GenerationStage stage, Clock::time_point now);

    int image() const { return image_; }
    int images() const { return images_; }
    int step() const { return step_; }
    int steps() const { return steps_; }
    // 0 to 1 over all the images, or -1 when the stage has no steps to count,
    // or they are not known yet
    // (the decode between two images keeps the share of the steps done).
    double share() const;
    // As of the last report; nothing when there is not enough to go by.
    std::optional<double> secondsLeft() const;

private:
    int             images_ = 1;
    int             steps_  = 0;
    int             image_  = 1;
    int             step_   = 0;
    GenerationStage stage_  = GenerationStage::Idle;
    // When the step or the image last moved, and the last report.
    Clock::time_point stepAt_{};
    Clock::time_point now_{};
    double timedSeconds_ = 0.0;   // of timedSteps_ steps
    int    timedSteps_   = 0;
    double endSeconds_   = 0.0;   // of timedEnds_ ends of an image
    int    timedEnds_    = 0;
};

// "8 s", "3 min" (from a minute on, rounded up), "1 h 5 min".
std::string shortDuration(double seconds);

}  // namespace jobs
