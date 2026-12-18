#pragma once
// The generation pipeline as the rest of the app sees it. No ONNX Runtime in
// this header: the sessions and their types stay inside src/sd/.
#include <functional>
#include "../core/GenerationParams.hpp"
#include "../../enum/enums.hpp"
#include "../../preview/LatentPreview.hpp"
#include <atomic>
#include <memory>
#include <stop_token>
#include <string>
#include <vector>

#include "../../failure/Notes.hpp"
#include "SdRun.hpp"
#include "../../engine/EngineClient.hpp"

namespace sd {

// What one run is asked for. The progress and the stop are its RunHooks.
struct RunRequest {
    std::string      prompt;
    std::string      negativePrompt;
    // Destination .png file (its parent directory is created if needed); a
    // batch writes <stem>_N<ext> for every image. Not read by a run on an
    // image in memory.
    std::string      outputPath;
    GenerationParams params;
    // Directory containing text_encoder.onnx, unet.onnx, vae_decoder.onnx,
    // and optionally text_encoder_2.onnx (SDXL) plus model.json.
    std::string      modelDir;
};

// What a Pipeline holds (SdPipeline.cpp): the model cache, the mutex of a run
// and whether an inference call failed.
struct PipelineState;

// The generation pipeline and the one image model it keeps loaded.
//
// A process has ONE: main() makes it and hands it to the window or to the
// command. One model per process is a real limit (two models do not fit on a
// 12 GB card), and a Pipeline is that limit made visible: its runs are
// serialised, and the model a run loaded stays for the next one. It must be
// released (releaseModels()) or destroyed while the CUDA runtime is alive, so
// before main() returns: see main().
class Pipeline {
public:
    Pipeline();
    ~Pipeline();
    Pipeline(const Pipeline&)            = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    // Full generation pipeline: model load → text encode → denoise → VAE decode → save.
    // Runs synchronously on the calling thread. The execution provider (CPU / CUDA /
    // DML) is the build's (USE_CUDA / USE_DML); where each session runs is the
    // model's ExecutionPlan, made at load (SdLoader.cpp).
    // `hooks` (SdRun.hpp): where progress goes and how the run is stopped. Each
    // jthread owns its own stop_source; request_stop() fires SetTerminate()
    // immediately via std::stop_callback, with no polling delay.
    // A run on an image in memory (the detailer) is runPipelineOnImage(),
    // SdPipelineImage.hpp.
    // True when every image asked for was made, false when a stop ended the
    // run before that. A stop asked during the last image's decode ends
    // nothing: the image is written and the answer is true.
    bool run(const RunRequest& request, const RunHooks& hooks = {});

    // The engine this pipeline runs the models of this version's import with
    // (engine/protocol.md, EngineRun.hpp): how it is started. Nothing is
    // started here: the first run that needs it does. Without this call such
    // a model is refused. main() gives the app's (engine::appLaunch).
    void useEngine(engine::Launch launch, engine::Times times = {});

    // The engine started now, and not by the first run that needs it: on the
    // calling thread until it is ready (a few seconds; the client's time at
    // most). Waits for no run. Nothing without an engine, when its Python is
    // not there, or while the packages are being changed; how it went is in
    // what onEngineState tells. `stop`: gives the start up.
    void startEngine(std::stop_token stop = {});
    // An engine that is not started again (engine::State::Unusable) may be:
    // the next start or run tries.
    void resetEngine();
    // Told of each change of the engine's state, from any thread, with why it
    // cannot be used when that is the state (engine::Client::onState). Empty:
    // nobody; once this returns the function of before is not called any more.
    void onEngineState(std::function<void(engine::State, const std::string& why)> told);
    // Run `action` while the engine does not run and is not started: for
    // what changes the Python packages under it (on Windows a running Python
    // holds their files, and anywhere it would go on with the old ones).
    // Waits for a running run() to return; a run asked meanwhile is refused
    // (engine::kWhyPaused), an ONNX run is not concerned. Afterwards the
    // engine may be used again whatever it said before, and is started.
    void withEngineStopped(const std::function<void()>& action);

    // Free the cached image model (its ONNX sessions and their VRAM), and the
    // one the engine keeps. The next
    // run() loads it again. Waits for a run on another thread to return: the
    // run holds a reference into the cache.
    void releaseModels();

    // Whether no image model is kept loaded now. False while a generation is
    // running (the answer would have to wait for it).
    bool noModelLoaded();

    // True once an inference call has failed in this pipeline for another reason than
    // a cancel (out of GPU memory, in practice). The model stays usable for the next
    // run, but freeing its sessions can then throw from inside ONNX Runtime, where
    // nothing can catch it: see main().
    bool inferenceFailureSeen() const;
    // Says one was seen without one: for generate --debug-gpu-error-exit, the
    // exit after a GPU error on purpose.
    void markInferenceFailureSeen();

    // For generate --debug-ort-profile: ONNX Runtime's profiler on each session
    // of the models loaded from now on, one file per session,
    // <prefix>_<session>_<time>.json, written when the session ends. Empty: off.
    // A model already loaded is not profiled: called before the first run.
    void profileSessions(const std::string& prefix);

    // Run `action` while no model is loaded and no generation is running: waits for
    // a running run() to return, frees the cached model and what was parsed
    // from its files, runs `action`, and only then lets the next run()
    // start. For replacing a model's files on disk (end of a re-import): the cache
    // is keyed by the model's directory, so without this the old weights would
    // stay in use, and on Windows a directory with an open file cannot be renamed.
    void withModelsReleased(const std::function<void()>& action);

    // For the code of src/sd/ort that runs on this pipeline
    // (runPipelineOnImage()); nothing else can use the type.
    PipelineState& state() { return *state_; }

private:
    std::unique_ptr<PipelineState> state_;
};

} // namespace sd