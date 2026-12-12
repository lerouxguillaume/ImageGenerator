#include "EnhancerSession.hpp"
#include "NullPromptEnhancer.hpp"
#include "../managers/Logger.hpp"

#include <chrono>
#include <utility>

namespace llm {

namespace {

template <class T>
bool ready(const std::future<T>& f) {
    return f.valid() && f.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

} // namespace

EnhancerSession::EnhancerSession(Loader load, std::function<void()> freeImageModels)
    : load_(std::move(load))
    , freeImageModels_(std::move(freeImageModels))
    , enhancer_(std::make_shared<NullPromptEnhancer>()) {}

EnhancerSession::~EnhancerSession() { stop_.source.request_stop(); }

EnhancerSession::State EnhancerSession::state() const {
    if (enhanceFuture_.valid())   return State::Enhancing;
    if (loadFuture_.valid())      return State::Loading;
    if (enhancer_->isAvailable()) return State::Ready;
    if (parked_)                  return State::Parked;
    return State::Unloaded;
}

bool EnhancerSession::offered() const {
    return !loading() && (enhancer_->isAvailable() || parked_);
}

void EnhancerSession::startLoad(const std::string& dir) {
    loadFuture_ = std::async(std::launch::async, [load = load_, dir] {
        const Logger::ThreadTag tag("llm");
        return load(dir);
    });
}

void EnhancerSession::loadOrPark(const std::string& dir, bool runBusy) {
    if (dir.empty()) return;
    if (runBusy) {
        parked_ = true;
        Logger::info("LLM folder changed during a generation: loaded on the next Enhance");
        return;
    }
    // No generation thread is alive here: nothing uses the image model that
    // is given back.
    if (freeImageModels_) freeImageModels_();
    startLoad(dir);
}

void EnhancerSession::setFolder(const std::string& dir, bool runBusy) {
    folder_           = dir;
    enhancer_         = std::make_shared<NullPromptEnhancer>();
    parked_           = false;
    enhanceAfterLoad_ = false;
    if (loadFuture_.valid()) {
        nextFolder_ = dir;   // after the load that runs (poll)
        return;
    }
    loadOrPark(dir, runBusy);
}

void EnhancerSession::park() {
    // An Enhance that runs holds its own reference to the model: stopped, or
    // it kept the LLM next to SDXL for 30 s at 1.5 s/step (QA pass 5, D5).
    if (enhanceFuture_.valid() && stop_.source.request_stop())
        Logger::info("Enhancement stopped: a generation was started");
    if (!enhancer_->isAvailable()) return;
    enhancer_ = std::make_shared<NullPromptEnhancer>();
    parked_   = true;
    Logger::info("LLM unloaded for the generation (reloaded on the next Enhance)");
}

EnhancerSession::Ask EnhancerSession::enhance(bool runBusy) {
    if (runBusy) return Ask::Refused;
    if (parked_ && !enhancer_->isAvailable()) {
        enhanceAfterLoad_ = true;
        if (!loadFuture_.valid()) {
            // No generation thread is alive here (checked above): nothing uses
            // the image model that is given back.
            if (freeImageModels_) freeImageModels_();
            startLoad(folder_);
        }
        return Ask::AfterLoad;
    }
    return Ask::StartNow;
}

void EnhancerSession::start(const LLMRequest& request) {
    std::shared_ptr<IPromptEnhancer> enhancer = enhancer_;
    stop_.source   = std::stop_source{};   // a fresh one per Enhance
    enhanceFuture_ = std::async(std::launch::async,
        [enhancer, request, stop = stop_.source.get_token()] {
            const Logger::ThreadTag tag("llm");
            return enhancer->transform(request, stop);
        });
}

EnhancerSession::Polled EnhancerSession::poll(bool runBusy) {
    Polled out;

    if (ready(loadFuture_)) {
        std::unique_ptr<IPromptEnhancer> loaded = loadFuture_.get();
        if (nextFolder_) {
            // Another folder was chosen meanwhile: this model is not the one
            // wanted. An empty folder leaves no model.
            const std::string next = std::move(*nextFolder_);
            nextFolder_.reset();
            loaded.reset();
            Logger::info("LLM load dropped: the folder changed while it was loading");
            loadOrPark(next, runBusy);
        } else {
            const bool usable = loaded && loaded->isAvailable();
            if (usable && runBusy) {
                // A generation started while the model was loading: not kept
                // next to the image model.
                loaded.reset();
                parked_ = true;
                Logger::info("LLM load finished during a generation: unloaded again");
            } else if (usable) {
                enhancer_ = std::move(loaded);
                parked_   = false;
            } else {
                enhancer_ = std::make_shared<NullPromptEnhancer>();
                // A failed reload keeps the bar, so the reason stays visible and
                // Enhance can be tried again; a failed first load hides it.
                parked_ = parked_ && enhanceAfterLoad_;
            }
            if (enhanceAfterLoad_) {
                enhanceAfterLoad_ = false;
                if (enhancer_->isAvailable()) {
                    out.wantsRequest = true;
                } else {
                    out.error = runBusy ? "a generation started first, try again when it is done"
                                        : "the language model could not be loaded";
                    Logger::error("Prompt enhancement failed: " + out.error);
                }
            }
        }
    }

    if (ready(enhanceFuture_)) {
        LLMResponse response = enhanceFuture_.get();
        out.ended = true;
        if (!stop_.source.stop_requested()) out.answer = std::move(response);
    }
    return out;
}

} // namespace llm
