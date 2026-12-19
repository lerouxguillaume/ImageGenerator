#pragma once
// The app's end of the engine (engine/protocol.md): the process started and
// ended, the handshake, one request at a time with its messages, a cancel, and
// what is done when the engine crashes, hangs or does not answer a cancel.
// No Qt, no ONNX Runtime and no rule of an image here: what a job holds is its
// caller's. domain_tests runs it against a fake engine (tests/engine/fake_engine.py).
#include "EngineMessages.hpp"
#include "../failure/Failure.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <stop_token>
#include <string>
#include <vector>

namespace engine {

// How the engine is started. The client does not know which Python or which
// device: it is given the command.
struct Launch {
    // The whole command line: the Python, "-m", "engine", "--device", ...,
    // with Subprocess::kChannelArg where the engine's own pipe is named
    // (after "--channel-fd" or "--channel-handle": channelFlag()).
    std::vector<std::string> command;
    std::filesystem::path    workDir;   // the folder that holds engine/
    // Each line of the engine's output (its log). None: the app's log, each
    // line marked as the engine's.
    std::function<void(const std::string&)> log;
};

// The flag that names the engine's pipe on this system.
const char* channelFlag();

// How long the client waits before it takes the engine for lost. Starting
// values (2026-12-18), to be set from what is measured on the card and on
// Windows (roadmap_engine.md, step 2 C and step 3).
struct Times {
    // From the start to `ready`: Python, then the import of torch and
    // diffusers, from a disk that may be cold.
    std::chrono::milliseconds ready{120'000};
    // Without any message while a request is in hand (the engine sends a beat
    // about every second): a hang.
    std::chrono::milliseconds silence{10'000};
    // From a cancel to the request's end. Past it the engine is ended: a long
    // decode or a file being read cannot be interrupted from inside.
    std::chrono::milliseconds cancel{20'000};
    // From its input closed to its exit, before it is killed.
    std::chrono::milliseconds end{3'000};
};

enum class State {
    Stopped,    // no process; the next request starts one
    Starting,   // started, `ready` not received yet
    Ready,
    Busy,       // a request in hand
    Unusable,   // not started again until reset(): whyUnusable() says why
};

// An engine that ends this many times in a row without having answered a
// request is not started again.
inline constexpr int kCrashesInARow = 3;

// Where the messages of a request go, on the thread that made the request.
// Each may be empty.
struct Events {
    std::function<void(const Stage&)>        stage;
    std::function<void(const Step&)>         step;
    std::function<void(const Tile&)>         tile;
    std::function<void(const ImageWritten&)> image;
    std::function<void(const Skipped&)>      skipped;
};

class Client {
public:
    explicit Client(Launch launch, Times times = {});
    ~Client();   // stop()
    Client(const Client&)            = delete;
    Client& operator=(const Client&) = delete;

    // Starts the engine if it does not run and waits for its `ready`; with
    // one running, answers at once. A request does this by itself: called
    // alone, it is the start made early (with the window). `stop`: asked
    // while the engine has not said `ready`, the start is given up, the
    // process ended, and the answer is a failure that counts as no crash.
    failure::Result<Ready> start(std::stop_token stop = {});

    // One request, on the calling thread until its answer. Requests from
    // several threads run one after the other. `stop`: a stop asked on it
    // sends the request's cancel (from the thread that asks). The answer of a
    // stopped request is a Done with `stopped`: never a failure, and also
    // when the engine had to be ended because it did not answer the cancel.
    //
    // A failure is the engine's own (failureOf) or the client's: the engine
    // could not be started, ended or stopped answering during the request (it
    // is started again by the next one), or is unusable.
    failure::Result<Done> load(const std::string& modelDir, const Events& events = {}, std::stop_token stop = {});
    failure::Result<Done> run(const Job& job, const Events& events = {}, std::stop_token stop = {});
    failure::Result<Done> upscale(const UpscaleRequest& request, const Events& events = {}, std::stop_token stop = {});
    // With no engine running there is nothing to release: answered at once,
    // and none is started for it.
    failure::Result<Done> release();

    // Ends the engine: its input closed, then killed if it has not left
    // within Times::end. Waits for a request in hand to return first (cancel
    // it before). The next request starts a new one.
    void stop();

    // After the cause of Unusable was dealt with (the packages repaired): the
    // next request starts the engine again.
    void reset();

    // Readable from any thread, for the window.
    State       state() const { return state_.load(); }
    std::string whyUnusable() const;
    // Told of each change of state, on the thread that makes it (a request's,
    // a start's, a stop's), with the client's own locks held: it hands the
    // news over and calls nothing of the client but state() and
    // whyUnusable(). Empty: nobody. Once this returns the function of before
    // is not called any more.
    void onState(std::function<void(State)> told);

private:
    struct Running;
    enum class End { Done, Failed, Crashed, Hung, CancelUnanswered };

    // `stopped`: set when the start was given up because `stop` was asked.
    failure::Result<Ready> startLocked(const std::stop_token& stop, bool* stopped = nullptr);
    void                   setState(State state);
    failure::Result<Done>  request(const std::function<std::string(std::int64_t)>& lineOf, const Events& events,
                                   const std::stop_token& stop);
    // Ends the process and its threads. `gently`: its input is closed and it
    // is given Times::end to leave. Returns its exit code when it left by
    // itself.
    std::optional<int> endProcess(bool gently);
    // The engine ended without having been asked to. `what`: one sentence;
    // the failure says after it whether the engine is started again.
    failure::Failure   crashed(const std::string& what, const std::string& detail);
    void               unusable(const std::string& why);

    const Launch launch_;
    const Times  times_;

    std::mutex               requestMutex_;   // a start, a request or a stop at a time
    std::unique_ptr<Running> running_;
    std::int64_t             nextId_  = 1;
    int                      crashes_ = 0;

    std::atomic<State> state_{State::Stopped};
    mutable std::mutex whyMutex_;
    std::string        why_;                  // set while Unusable
    std::mutex                 toldMutex_;
    std::function<void(State)> told_;         // onState()
};

} // namespace engine
