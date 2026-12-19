#pragma once
// A run made by the engine (engine/protocol.md) in the place of the ONNX path:
// Pipeline::run goes here for a model folder of the engine's format. C++ keeps
// what it had: the size of the run, the cut of the prompts, the noise each
// image starts from, the PNG and its generation data. The engine loads the
// model, encodes the text, denoises and decodes.
#include "../core/SdModelConfig.hpp"
#include "../ort/SdPipeline.hpp"
#include "../ort/Upscaler.hpp"
#include "../../engine/EngineClient.hpp"

#include <filesystem>
#include <memory>
#include <mutex>

namespace sd {

// The pipeline's engine: none until Pipeline::useEngine.
struct EngineSide {
    std::unique_ptr<engine::Client> client;
    std::filesystem::path           python;   // what starts it, to say when it is not there
    // A job was given to it since its last release: it may keep a model on
    // the card.
    bool                            mayHoldModel = false;

    // The Python packages are being changed (Pipeline::withEngineStopped):
    // the engine is not started and a run is refused. Changed with the
    // pipeline's mutex and `starting` both held.
    bool                            paused = false;
    // An early start (Pipeline::startEngine), which does not take the
    // pipeline's mutex: it must not wait for a run.
    std::mutex                      starting;

    bool holdsModel() const;
    // Asks the engine to let its model go. Nothing with no engine running.
    void releaseModel();
};

// The run. `cfg`: the model's, as read from its folder. True when every image
// asked for was made, false when a stop ended the run before; a failure is
// thrown as the ONNX path throws it.
bool runThroughEngine(EngineSide& side, const RunRequest& request, const RunHooks& hooks, ModelConfig cfg);

// `bgr` (8-bit, 3 channels) enlarged by `upscaler` through the engine, tile
// by tile as engine::upscaleOf plans it. An empty Mat when stopped. Called
// with the pipeline's mutex held (sd::upscaleOnEngine).
cv::Mat upscaleThroughEngine(EngineSide& side, const cv::Mat& bgr, const upscale::UpscalerInfo& upscaler,
                             const UpscaleProgress& progress, std::stop_token stopToken, bool onCpu);

} // namespace sd
