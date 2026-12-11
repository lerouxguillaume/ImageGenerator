#include "JobRunner.hpp"

#include "../managers/Logger.hpp"

#include <exception>
#include <string>
#include <utility>

namespace jobs {

Runner::~Runner() {
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
}

bool Runner::post(Job job) {
    if (busy() || !job.work) return false;
    status_.begin(job.firstStage, job.firstImage, job.images);
    stopAsked_ = false;
    const int runId = status_.start();
    thread_ = std::jthread([this, work = std::move(job.work), runId](std::stop_token stop) {
        // The job's lines in the log, told from the window's and from those of
        // the job before.
        const Logger::ThreadTag tag("job " + std::to_string(runId));
        JobOutcome outcome;
        try {
            outcome = work(std::move(stop), status_.progress());
        } catch (const std::exception& e) {
            // Not expected (the work catches its own): never a terminate.
            failure::Failure f = failure::of(e);
            Logger::error("Job failed outside its own handling: " + f.logText());
            outcome = JobOutcome::failed(std::move(f));
        } catch (...) {
            Logger::error("Job failed outside its own handling: unknown error");
            outcome = JobOutcome::failed(failure::unknown("Unknown error. See log for details."));
        }
        status_.finish(runId, std::move(outcome));
    });
    return true;
}

void Runner::stop() {
    if (!busy()) return;
    stopAsked_ = true;
    thread_.request_stop();
}

std::optional<JobOutcome> Runner::collect() {
    if (!busy() || !status_.finished()) return std::nullopt;
    thread_.join();   // at once: the worker has returned
    status_.clearFinished();
    stopAsked_ = false;
    return status_.outcome();
}

} // namespace jobs
