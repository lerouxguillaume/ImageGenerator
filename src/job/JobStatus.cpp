#include "JobStatus.hpp"

#include <utility>

JobStatus::JobStatus() {
    step.listenThrough(&listener_);
    stepTotal.listenThrough(&listener_);
    image.listenThrough(&listener_);
    imageTotal.listenThrough(&listener_);
    stage.listenThrough(&listener_);
}

void JobStatus::begin(GenerationStage first, int firstImage, int images) {
    step.store(0);
    stepTotal.store(0);
    image.store(firstImage);
    imageTotal.store(images);
    stage.store(first);
    clearOutcome();
}

GenerationProgress JobStatus::progress() {
    GenerationProgress p;
    p.step         = &step;
    p.stepTotal    = &stepTotal;
    p.currentImage = &image;
    p.imageTotal   = &imageTotal;
    p.stage        = &stage;
    p.preview      = &preview;
    return p;
}

// Under the mutex: a start() between finish()'s comparison and its store would
// otherwise let the old run mark the new one finished.
int JobStatus::start() {
    std::lock_guard<std::mutex> lock(m_);
    finished_.store(false);
    return ++runId_;
}

void JobStatus::finish(int runId, JobOutcome outcome) {
    {
        std::lock_guard<std::mutex> lock(m_);
        if (runId_ != runId) return;
        outcome_ = std::move(outcome);
        finished_.store(true);
    }
    // After the lock: the listener may be answered at once by a reader.
    if (listener_) listener_();
}

void JobStatus::fail(std::string message) {
    std::lock_guard<std::mutex> lock(m_);
    outcome_ = JobOutcome::failed(std::move(message));
}

void JobStatus::note(std::string title, std::string message) {
    std::lock_guard<std::mutex> lock(m_);
    outcome_ = JobOutcome::nothing(std::move(title), std::move(message));
}

void JobStatus::clearOutcome() {
    std::lock_guard<std::mutex> lock(m_);
    outcome_ = {};
}

JobOutcome JobStatus::outcome() const {
    std::lock_guard<std::mutex> lock(m_);
    return outcome_;
}
