#pragma once
// What every job of GenerationService does around its own work: an exception
// becomes a Failed outcome (failure::of: the user's text in the banner, the
// detail in the log), never an escape from the worker thread; a job done marks its stage Done; the preview is emptied
// whatever the ending, so that the last frame is not the next run's.
// Headless and a template, so that domain_tests run it with stand-in jobs.
#include "GenerationProgress.hpp"
#include "JobStatus.hpp"
#include "../managers/Logger.hpp"
#include "../platform/CrashTrace.hpp"

#include <exception>
#include <string>
#include <utility>

namespace jobs {

// The words of a job in the log and in the banner.
struct JobNames {
    const char* log;       // "Upscale": the log line is "Upscale failed: <what>"
    const char* unknown;   // the banner's text for an exception that is not a std::exception
};

// `fn` does the job and returns Done, Stopped or Nothing; it may throw.
template <class Fn>
JobOutcome runJob(const JobNames& names, const GenerationProgress& progress, Fn&& fn) {
    // A library of the card may put its own crash filter in place of ours
    // when it loads, during a run (platform/CrashTrace.hpp).
    crashtrace::ensureInstalled();
    JobOutcome outcome;
    try {
        outcome = std::forward<Fn>(fn)();
    } catch (const std::exception& e) {
        failure::Failure f = failure::of(e);
        Logger::error(std::string(names.log) + " failed: " + f.logText());
        outcome = JobOutcome::failed(std::move(f));
    } catch (...) {
        Logger::error(std::string(names.log) + " failed: unknown error");
        outcome = JobOutcome::failed(failure::unknown(names.unknown));
    }
    if (outcome.kind == JobOutcome::Kind::Done && progress.stage)
        progress.stage->store(GenerationStage::Done);
    if (progress.preview) progress.preview->clear();
    crashtrace::ensureInstalled();
    return outcome;
}

} // namespace jobs
