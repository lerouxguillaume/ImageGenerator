#include "Task.hpp"

#include "../platform/Subprocess.hpp"

namespace jobs {

Task::~Task() {
    cancel();
    wait();
}

void Task::cancel() {
    cancel_.store(true);
    if (thread_.joinable()) thread_.request_stop();
    std::lock_guard lock(processMutex_);
    if (process_) process_->kill();
}

RunControl Task::control() {
    RunControl control;
    control.cancel    = &cancel_;
    control.onProcess = [this](const std::shared_ptr<Subprocess>& sub) {
        std::lock_guard lock(processMutex_);
        process_ = sub;
        // As each owner did. The hook is called before the process starts,
        // where kill() does nothing: runToCompletion looks at the flag again
        // after the start for that case.
        if (sub && cancel_.load()) sub->kill();
    };
    return control;
}

void Task::wait() {
    if (thread_.joinable()) thread_.join();
}

} // namespace jobs
