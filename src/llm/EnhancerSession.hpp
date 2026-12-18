#pragma once
// The life of the prompt enhancer's language model: loaded from its folder in
// the background, given back before a generation (the LLM keeps about 3.2 GB of
// VRAM; next to SDXL the UNet spilled into shared memory and ran 20x slower,
// QA pass 4), loaded again by the next Enhance, and one Enhance at a time.
// Written for the window of before (SFML), which polled it; the Qt window
// has no Enhance yet (roadmap.md, "The window: what is left"). Headless: the model's loading and the image
// model's release are given by the caller (the window passes
// PromptEnhancerFactory::create and sd::Pipeline::releaseModels), so the domain
// tests run it with a stand-in.
//
// Used from one thread (the window's); the load and the Enhance run on their
// own threads, collected by poll().
#include "IPromptEnhancer.hpp"

#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <stop_token>
#include <string>

namespace llm {

class EnhancerSession {
public:
    using Loader = std::function<std::unique_ptr<IPromptEnhancer>(const std::string& dir)>;

    EnhancerSession(Loader load, std::function<void()> freeImageModels);
    EnhancerSession(const EnhancerSession&)            = delete;
    EnhancerSession& operator=(const EnhancerSession&) = delete;
    // Stops an Enhance that runs (it returns within one token) and waits for
    // the threads: closing the app does not wait for a whole answer.
    ~EnhancerSession();

    enum class State {
        Unloaded,    // no folder, or its model could not be loaded
        Loading,
        Ready,
        Parked,      // given back for a generation; the next Enhance loads it again
        Enhancing,
    };
    State state() const;
    bool  loading() const { return loadFuture_.valid(); }
    // The Enhance bar is offered: no load running, and a model loaded or parked.
    bool  offered() const;

    // The folder of the model (at start, and when the settings change it). A
    // new folder forgets the model and a waiting Enhance, and is loaded; asked
    // while a load runs, it is loaded after it (that load is dropped). An empty
    // folder leaves no model, and cancels a load that is waiting.
    // The image model is given back before the load (freeImageModels), as for
    // an Enhance: the LLM is never kept beside it. `runBusy`: a generation is
    // alive and uses the image model, so nothing is loaded now; the session is
    // parked and the next Enhance loads the folder.
    void setFolder(const std::string& dir, bool runBusy);

    // Before a generation, an upscale, a Detail or a training: an Enhance that
    // runs is stopped (its answer is not given), and a loaded model is unloaded.
    void park();

    // Enhance was clicked (the caller has checked that none is running).
    enum class Ask {
        StartNow,    // call start() with the request
        AfterLoad,   // parked: loading again; poll() asks for the request when loaded
        Refused,     // a run is alive: loading now would take the VRAM it uses
    };
    // A parked model is loaded again after the image model is given back
    // (freeImageModels): loaded next to it, the LLM spilled into shared memory
    // and an Enhance took 11-32 s after an SDXL run (QA pass 5).
    Ask enhance(bool runBusy);
    // Starts the Enhance with this request.
    void start(const LLMRequest& request);

    struct Polled {
        // The load an Enhance waited for has ended with a model: build the
        // request now and call start().
        bool wantsRequest = false;
        // An Enhance has ended; `answer` is its answer, none when it was
        // stopped by park() (not applied behind the run's back, QA pass 5, D5).
        bool ended = false;
        std::optional<LLMResponse> answer;
        // Why the Enhance that waited for a load cannot run; empty when none.
        std::string error;
    };
    // Once per frame. `runBusy`: a generation is alive (a model loaded during
    // it is given back at once).
    Polled poll(bool runBusy);

private:
    void startLoad(const std::string& dir);
    // A folder to load now: parked instead while a run is alive, and after the
    // image model is given back otherwise. Nothing for an empty folder.
    void loadOrPark(const std::string& dir, bool runBusy);

    Loader                           load_;
    std::function<void()>            freeImageModels_;
    std::string                      folder_;
    std::shared_ptr<IPromptEnhancer> enhancer_;
    std::future<std::unique_ptr<IPromptEnhancer>> loadFuture_;
    // A folder asked for while a load was running (empty: no model wanted).
    // The running load is never assigned over: its future would block.
    std::optional<std::string>       nextFolder_;
    bool                             parked_         = false;
    bool                             enhanceAfterLoad_ = false;
    std::future<LLMResponse>         enhanceFuture_;
    // Last on purpose: members are destroyed in reverse order, so the stop is
    // requested before the futures' destructors wait for their threads.
    struct StopOnDestroy {
        std::stop_source source;
        ~StopOnDestroy() { source.request_stop(); }
    } stop_;
};

} // namespace llm
