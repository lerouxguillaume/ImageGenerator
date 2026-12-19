#include "EngineClient.hpp"

#include "../managers/Logger.hpp"
#include "../platform/Subprocess.hpp"

#include <condition_variable>
#include <deque>
#include <optional>
#include <thread>
#include <utility>

namespace engine {

namespace {

using Clock = std::chrono::steady_clock;

std::string seconds(std::chrono::milliseconds time) {
    if (time.count() < 1000) return std::to_string(time.count()) + " ms";
    return std::to_string((time.count() + 500) / 1000) + " s";
}

std::string exitText(const std::optional<int>& code) {
    if (!code) return "it had to be ended";
    if (*code < 0) return "ended by signal " + std::to_string(-*code);
    return "exit code " + std::to_string(*code);
}

} // namespace

const char* channelFlag() { return Subprocess::kChannelIsHandle ? "--channel-handle" : "--channel-fd"; }

// One engine process, with the two threads that read it.
struct Client::Running {
    Subprocess  process;
    std::thread logThread;
    std::thread messageThread;

    std::mutex              mutex;      // the fields below
    std::condition_variable changed;
    std::deque<Message>     inbox;
    bool                    closed = false;                 // the engine's pipe reached its end
    bool                    woken  = false;                 // a cancel was just asked
    std::optional<Clock::time_point> cancelAt;

    std::mutex writeMutex;              // the request's thread and the one that asks a cancel
    Ready      ready;

    bool write(const std::string& line) {
        std::lock_guard lock(writeMutex);
        return process.writeLine(line);
    }

    // The next message, or nothing at `deadline`, at the pipe's end or when a
    // cancel was asked meanwhile (the caller then looks at its times again).
    std::optional<Message> next(Clock::time_point deadline) {
        std::unique_lock lock(mutex);
        changed.wait_until(lock, deadline, [&] { return !inbox.empty() || closed || woken; });
        woken = false;
        if (inbox.empty()) return std::nullopt;
        Message message = std::move(inbox.front());
        inbox.pop_front();
        return message;
    }

    bool isClosed() {
        std::lock_guard lock(mutex);
        return closed && inbox.empty();
    }
};

Client::Client(Launch launch, Times times) : launch_(std::move(launch)), times_(times) {}

Client::~Client() { stop(); }

void Client::onState(std::function<void(State)> told) {
    std::lock_guard lock(toldMutex_);
    told_ = std::move(told);
}

void Client::setState(State state) {
    if (state_.exchange(state) == state) return;
    std::lock_guard lock(toldMutex_);
    if (told_) told_(state);
}

std::string Client::whyUnusable() const {
    std::lock_guard lock(whyMutex_);
    return why_;
}

void Client::unusable(const std::string& why) {
    {
        std::lock_guard lock(whyMutex_);
        why_ = why;
    }
    setState(State::Unusable);
    Logger::error("Engine: " + why);
}

void Client::reset() {
    std::lock_guard lock(requestMutex_);
    if (state_ != State::Unusable) return;
    {
        std::lock_guard why(whyMutex_);
        why_.clear();
    }
    crashes_ = 0;
    setState(State::Stopped);
}

failure::Failure Client::crashed(const std::string& what, const std::string& detail) {
    ++crashes_;
    Logger::error("Engine: " + what + (detail.empty() ? "" : " (" + detail + ")") + "; "
                  + std::to_string(crashes_) + " in a row");
    if (crashes_ >= kCrashesInARow) {
        unusable("The image engine stopped " + std::to_string(crashes_)
                 + " times in a row and is not started again. The last time: " + what
                 + " The log says more.");
        return failure::other(whyUnusable(), detail);
    }
    setState(State::Stopped);
    return failure::other(what + " It is started again at the next run.", detail);
}

std::optional<int> Client::endProcess(bool gently) {
    if (!running_) return std::nullopt;
    Running& r = *running_;
    {
        std::lock_guard lock(r.writeMutex);
        r.process.closeInput();
    }
    std::optional<int> code = r.process.waitFor(gently ? times_.end : std::chrono::milliseconds(0));
    // Whatever is left of it and of what it started: the two pipes then reach
    // their end, which is what the two threads wait for.
    r.process.terminateAndReap();
    if (r.logThread.joinable()) r.logThread.join();
    if (r.messageThread.joinable()) r.messageThread.join();
    running_.reset();
    return code;
}

void Client::stop() {
    std::lock_guard lock(requestMutex_);
    if (!running_) return;
    const std::optional<int> code = endProcess(true);
    Logger::info("Engine stopped (" + exitText(code) + ")");
    if (state_ != State::Unusable) setState(State::Stopped);
}

failure::Result<Ready> Client::start(std::stop_token stop) {
    std::lock_guard lock(requestMutex_);
    return startLocked(stop);
}

failure::Result<Ready> Client::startLocked(const std::stop_token& stop, bool* stopped) {
    if (state_ == State::Unusable) return failure::other(whyUnusable());
    if (running_) return running_->ready;

    setState(State::Starting);
    running_ = std::make_unique<Running>();
    Running& r = *running_;
    std::string command;
    for (const std::string& arg : launch_.command) command += (command.empty() ? "" : " ") + arg;
    Logger::info("Engine starting: " + command);
    if (!r.process.startTalking(launch_.command, launch_.workDir)) {
        const int error = r.process.lastError();
        running_.reset();
        return crashed("The image engine could not be started.",
                       launch_.command.empty() ? "no command" : launch_.command.front()
                           + (error ? ", system error " + std::to_string(error) : ""));
    }
    std::function<void(const std::string&)> log = launch_.log;
    if (!log) log = [](const std::string& line) { Logger::info("[engine] " + line); };
    r.logThread = std::thread([&r, log] {
        std::string line;
        while (r.process.readLine(line)) log(line);
    });
    r.messageThread = std::thread([&r] {
        std::string line;
        while (r.process.readMessageLine(line)) {
            failure::Result<Message> message = parse(line);
            if (!message) {
                // Not answered: what the engine meant cannot be known. A
                // request it was the answer of ends by the silence.
                Logger::error("Engine: " + message.failure().logText() + ": " + line.substr(0, 300));
                continue;
            }
            {
                std::lock_guard lock(r.mutex);
                r.inbox.push_back(std::move(message).value());
            }
            r.changed.notify_all();
        }
        {
            std::lock_guard lock(r.mutex);
            r.closed = true;
        }
        r.changed.notify_all();
    });

    // The handshake: the first message says whether this engine can be used.
    // Waited for in short turns: a stop asked meanwhile gives the start up.
    const Clock::time_point readyBy = Clock::now() + times_.ready;
    std::optional<Message>  first;
    while (true) {
        first = r.next(std::min(readyBy, Clock::now() + std::chrono::milliseconds(100)));
        if (first || r.isClosed() || Clock::now() >= readyBy) break;
        if (stop.stop_requested()) {
            endProcess(false);
            setState(State::Stopped);
            Logger::info("Engine: its start was stopped before it was ready");
            if (stopped) *stopped = true;
            return failure::other("The start of the image engine was stopped.");
        }
    }
    if (!first) {
        const bool left = r.isClosed();
        const std::optional<int> code = endProcess(left);
        return left ? crashed("The image engine ended while it was starting.", exitText(code))
                    : crashed("The image engine did not start within " + seconds(times_.ready) + ".", {});
    }
    if (const auto* fatal = std::get_if<Fatal>(&*first)) {
        const Fatal said = *fatal;
        const std::optional<int> code = endProcess(true);
        if (said.kind == kFatalInternal) return crashed("The image engine could not start: " + said.message, exitText(code));
        // Its packages or its device: starting it again changes nothing.
        unusable(said.message);
        return failure::other(said.message, "engine: " + said.kind + ", " + exitText(code));
    }
    const auto* ready = std::get_if<Ready>(&*first);
    if (!ready) {
        endProcess(false);
        return crashed("The image engine did not start as expected.", "its first message is not ready");
    }
    if (ready->protocol != kProtocolVersion) {
        const int theirs = ready->protocol;
        endProcess(true);
        unusable("The image engine is of another version than the app (its protocol is "
                 + std::to_string(theirs) + ", the app's is " + std::to_string(kProtocolVersion)
                 + "): the app's files are not all of the same version. Copy the app's folder again.");
        return failure::other(whyUnusable());
    }
    r.ready = *ready;
    std::string versions;
    for (const auto& [name, version] : ready->versions) versions += (versions.empty() ? "" : ", ") + name + " " + version;
    Logger::info("Engine ready: protocol " + std::to_string(ready->protocol) + "; " + versions + "; "
                 + ready->deviceKind + " (" + ready->deviceName
                 + (ready->deviceMemoryMb ? ", " + std::to_string(ready->deviceMemoryMb) + " MiB" : "")
                 + (ready->deviceRuntime.empty() ? "" : ", " + ready->deviceRuntime) + ")");
    setState(State::Ready);
    return r.ready;
}

failure::Result<Done> Client::load(const std::string& modelDir, const Events& events, std::stop_token stop) {
    return request([&](std::int64_t id) { return loadLine(id, modelDir); }, events, stop);
}

failure::Result<Done> Client::run(const Job& job, const Events& events, std::stop_token stop) {
    return request([&](std::int64_t id) { return jobLine(id, job); }, events, stop);
}

failure::Result<Done> Client::upscale(const UpscaleRequest& asked, const Events& events, std::stop_token stop) {
    return request([&](std::int64_t id) { return upscaleLine(id, asked); }, events, stop);
}

failure::Result<Done> Client::release() {
    {
        std::lock_guard lock(requestMutex_);
        if (!running_) return Done{};
    }
    return request([](std::int64_t id) { return releaseLine(id); }, {}, {});
}

failure::Result<Done> Client::request(const std::function<std::string(std::int64_t)>& lineOf, const Events& events,
                                      const std::stop_token& stop) {
    std::lock_guard lock(requestMutex_);
    const std::int64_t id = nextId_++;
    {
        // A stop of the request asked while the engine starts ends the start:
        // the request is then stopped, as one stopped while it ran.
        bool startStopped = false;
        if (failure::Result<Ready> started = startLocked(stop, &startStopped); !started) {
            if (!startStopped) return started.failure();
            Done stoppedEarly;
            stoppedEarly.id      = id;
            stoppedEarly.stopped = true;
            return stoppedEarly;
        }
    }
    Running& r = *running_;

    std::string        line;
    try {
        line = lineOf(id);
    } catch (const failure::Error& e) {
        return e.failure();
    }

    setState(State::Busy);
    End              end = End::Crashed;
    Done             done;
    failure::Failure failed;
    if (r.write(line)) {
        {
            std::lock_guard fresh(r.mutex);
            r.cancelAt.reset();
            r.woken = false;
        }
        // A stop asked from now on (or already asked) sends the cancel, from
        // the thread that asks. Gone before the process is ended below.
        const std::stop_callback onStop(stop, [&r, id] {
            Logger::info("Engine: cancel of request " + std::to_string(id));
            r.write(cancelLine(id));
            {
                std::lock_guard asked(r.mutex);
                r.cancelAt = Clock::now();
                r.woken    = true;
            }
            r.changed.notify_all();
        });

        Clock::time_point lastHeard = Clock::now();
        while (true) {
            std::optional<Clock::time_point> cancelAt;
            {
                std::lock_guard read(r.mutex);
                cancelAt = r.cancelAt;
            }
            if (cancelAt && Clock::now() >= *cancelAt + times_.cancel) {
                end = End::CancelUnanswered;
                break;
            }
            Clock::time_point deadline = lastHeard + times_.silence;
            if (cancelAt) deadline = std::min(deadline, *cancelAt + times_.cancel);
            const std::optional<Message> message = r.next(deadline);
            if (!message) {
                if (r.isClosed()) {
                    end = End::Crashed;
                    break;
                }
                if (Clock::now() >= lastHeard + times_.silence) {
                    end = End::Hung;
                    break;
                }
                continue;   // a cancel was asked, or its time is to be looked at
            }
            lastHeard = Clock::now();
            if (std::holds_alternative<Beat>(*message)) continue;
            const std::optional<std::int64_t> about = idOf(*message);
            if (const auto* refused = std::get_if<Failed>(&*message); refused && !about) {
                // The engine could not read a line: this request's, as it is
                // the only one sent.
                end    = End::Failed;
                failed = failure::other("The image engine could not read the app's request.", refused->message);
                break;
            }
            if (about != id) {
                Logger::warn("Engine: a message about request " + (about ? std::to_string(*about) : std::string("none"))
                             + " while request " + std::to_string(id) + " is in hand; passed over");
                continue;
            }
            if (const auto* stage = std::get_if<Stage>(&*message)) {
                if (events.stage) events.stage(*stage);
            } else if (const auto* step = std::get_if<Step>(&*message)) {
                if (events.step) events.step(*step);
            } else if (const auto* tile = std::get_if<Tile>(&*message)) {
                if (events.tile) events.tile(*tile);
            } else if (const auto* image = std::get_if<ImageWritten>(&*message)) {
                if (events.image) events.image(*image);
            } else if (const auto* skipped = std::get_if<Skipped>(&*message)) {
                if (events.skipped) events.skipped(*skipped);
            } else if (const auto* answer = std::get_if<Done>(&*message)) {
                end  = End::Done;
                done = *answer;
                break;
            } else if (const auto* refused = std::get_if<Failed>(&*message)) {
                end    = End::Failed;
                failed = failureOf(*refused);
                break;
            }
        }
    }

    switch (end) {
        case End::Done:
            crashes_ = 0;
            setState(State::Ready);
            return done;
        case End::Failed:
            crashes_ = 0;   // it answered: the engine itself is well
            setState(State::Ready);
            Logger::error("Engine: request " + std::to_string(id) + " failed: " + failed.logText());
            return failed;
        case End::CancelUnanswered: {
            Logger::warn("Engine: the cancel of request " + std::to_string(id) + " was not answered within "
                         + seconds(times_.cancel) + "; the engine is ended and will be started again");
            endProcess(false);
            setState(State::Stopped);
            Done stopped;
            stopped.id      = id;
            stopped.stopped = true;
            return stopped;
        }
        case End::Hung:
            endProcess(false);
            return crashed("The image engine stopped answering and was ended.",
                           "no message for " + seconds(times_.silence));
        case End::Crashed:
        default: {
            const std::optional<int> code = endProcess(true);
            return crashed("The image engine stopped unexpectedly.",
                           exitText(code));
        }
    }
}

} // namespace engine
