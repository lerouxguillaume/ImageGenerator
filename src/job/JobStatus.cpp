#include "JobStatus.hpp"

#include <utility>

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

void JobStatus::finish(int runId) {
    std::lock_guard<std::mutex> lock(m_);
    if (runId_ == runId) finished_.store(true);
}

void JobStatus::fail(std::string message) {
    std::lock_guard<std::mutex> lock(m_);
    outcome_ = {JobOutcome::Kind::Failed, kFailedTitle, std::move(message)};
}

void JobStatus::nothing(std::string title, std::string message) {
    std::lock_guard<std::mutex> lock(m_);
    outcome_ = {JobOutcome::Kind::Nothing, std::move(title), std::move(message)};
}

void JobStatus::clearOutcome() {
    std::lock_guard<std::mutex> lock(m_);
    outcome_ = {};
}

JobOutcome JobStatus::outcome() const {
    std::lock_guard<std::mutex> lock(m_);
    return outcome_;
}
