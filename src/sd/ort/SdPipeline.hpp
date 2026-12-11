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

namespace sd {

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
    // outputPath: destination .png file (its parent directory is created if needed).
    // modelDir:   directory containing text_encoder.onnx, unet.onnx, vae_decoder.onnx,
    //             and optionally text_encoder_2.onnx (SDXL) plus model.json.
    // progressStep: if non-null, incremented after each denoising step.
    // currentImage: if non-null, set to the 1-based index of the image being generated.
    // stopToken: each jthread owns its own stop_source; request_stop() fires SetTerminate()
    // immediately via std::stop_callback, with no polling delay.
    // stage: if non-null, updated at each pipeline phase so the UI can show meaningful labels.
    // preview: if non-null, gets the image forming at each denoising step (LatentPreview.hpp).
    // A run on an image in memory (the detailer) is runPipelineOnImage(),
    // SdPipelineImage.hpp.
    void run(const std::string& prompt,
             const std::string& neg_prompt,
             const std::string& outputPath,
             const GenerationParams& params,
             const std::string& modelDir,
             std::atomic<int>*             progressStep,
             std::atomic<int>*             currentImage,
             std::stop_token               stopToken = {},
             std::atomic<GenerationStage>* stage     = nullptr,
             preview::Slot*                preview   = nullptr,
             failure::Notes*               notes     = nullptr);

    // Free the cached image model (its ONNX sessions and their VRAM). The next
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