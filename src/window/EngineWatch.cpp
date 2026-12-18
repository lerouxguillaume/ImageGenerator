#include "EngineWatch.hpp"

#include "../sd/ort/SdPipeline.hpp"

#include <utility>

namespace window {

EngineWatch::EngineWatch(sd::Pipeline& pipeline, Raise raise, QObject* parent)
    : QObject(parent), pipeline_(pipeline), raise_(std::move(raise)) {
    // Told on the thread that changed the state (a run's, a start's): handed
    // over to the window's.
    pipeline_.onEngineState([this](engine::State state, const std::string& why) {
        QMetaObject::invokeMethod(this, [this, state, why] { told(state, why); }, Qt::QueuedConnection);
    });
}

EngineWatch::~EngineWatch() {
    pipeline_.onEngineState({});
    thread_.request_stop();
    if (thread_.joinable()) thread_.join();
}

void EngineWatch::start() {
    if (starting_.exchange(true)) return;
    if (thread_.joinable()) thread_.join();   // the start of before, which has ended
    thread_ = std::jthread([this](std::stop_token stop) {
        pipeline_.startEngine(std::move(stop));
        starting_ = false;
    });
}

void EngineWatch::retry() {
    pipeline_.resetEngine();
    start();
}

void EngineWatch::told(engine::State state, const std::string& why) {
    const engine::Status now = engine::statusOf(state, why);
    if (now == status_) return;
    const bool newFailure = !now.failureTitle.empty()
                            && (now.failureTitle != status_.failureTitle || now.failureText != status_.failureText);
    status_ = now;
    if (newFailure)
        raise_(notice::Kind::Error, now.failureTitle, now.failureText, {engine::kRetryCommand, now.retryText});
    emit changed();
}

}  // namespace window
