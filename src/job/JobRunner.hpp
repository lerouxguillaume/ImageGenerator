#pragma once
// The one worker of the Generate screen: a generation, an upscale, a detail,
// a contact sheet or a recolour, one at a time, on its own thread. It owns
// the job's JobStatus (what the window shows) and says how the job ended.
// Headless: domain_tests run it with stand-in jobs.
//
// Used from one thread (the window's): post, stop, collect. The job itself
// runs on the worker and writes only through the status.
#include "GenerationProgress.hpp"
#include "JobStatus.hpp"

#include <functional>
#include <optional>
#include <stop_token>
#include <thread>

namespace jobs {

struct Job {
    // Where the progress box starts (JobStatus::begin).
    GenerationStage firstStage = GenerationStage::Idle;
    int             firstImage = 1;
    int             images     = 1;
    // The work: returns how it ended, and does not throw (GenerationService's
    // runs do not; anything thrown all the same ends as Failed).
    std::function<JobOutcome(std::stop_token, GenerationProgress)> work;
};

class Runner {
public:
    Runner() = default;
    Runner(const Runner&)            = delete;
    Runner& operator=(const Runner&) = delete;
    // A job still running is asked to stop and waited for.
    ~Runner();

    // Starts `job`. False, and nothing done, while another is not collected.
    bool post(Job job);
    // Asks the running job to stop; it ends as Stopped when it sees it.
    void stop();
    // A job was posted and is not collected yet (running, or ended and not
    // collected).
    bool busy() const { return thread_.joinable(); }
    // stop() was called for the job not collected yet.
    bool stopAsked() const { return busy() && stopAsked_; }
    // The job's end, once: its outcome when it has ended (the worker is then
    // joined), nothing while it runs or when nothing was posted. The outcome
    // also stays in status() for the banner.
    std::optional<JobOutcome> collect();

    JobStatus&       status()       { return status_; }
    const JobStatus& status() const { return status_; }

private:
    JobStatus    status_;
    bool         stopAsked_ = false;
    // Last member: stopped and joined before the status goes.
    std::jthread thread_;
};

} // namespace jobs
