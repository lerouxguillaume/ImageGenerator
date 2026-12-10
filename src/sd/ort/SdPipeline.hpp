#pragma once
// The generation pipeline as the rest of the app sees it. No ONNX Runtime in
// this header: the sessions and their types stay inside src/sd/.
#include <functional>
#include "../core/GenerationParams.hpp"
#include "../../enum/enums.hpp"
#include "../../preview/LatentPreview.hpp"
#include <atomic>
#include <stop_token>
#include <string>
#include <vector>

namespace sd {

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
void runPipeline(const std::string& prompt,
                 const std::string& neg_prompt,
                 const std::string& outputPath,
                 const GenerationParams& params,
                 const std::string& modelDir,
                 std::atomic<int>*             progressStep,
                 std::atomic<int>*             currentImage,
                 std::stop_token               stopToken = {},
                 std::atomic<GenerationStage>* stage     = nullptr,
                 preview::Slot*                preview   = nullptr);

// Free the cached image model (its ONNX sessions and their VRAM). The next
// runPipeline() loads it again. Must NOT be called while runPipeline() is
// running on another thread: the pipeline holds a reference into the cache.
void releaseLoadedModels();

// Whether no image model is kept loaded now. False while a generation is
// running (the answer would have to wait for it).
bool noModelLoaded();

// True once an inference call has failed in this process for another reason than
// a cancel (out of GPU memory, in practice). The model stays usable for the next
// run, but freeing its sessions can then throw from inside ONNX Runtime, where
// nothing can catch it: see main().
bool inferenceFailureSeen();

// Run `action` while no model is loaded and no generation is running: waits for
// a running runPipeline() to return, frees the cached model and what was parsed
// from its files, runs `action`, and only then lets the next runPipeline()
// start. For replacing a model's files on disk (end of a re-import): the cache
// is keyed by the model's directory, so without this the old weights would
// stay in use, and on Windows a directory with an open file cannot be renamed.
void withLoadedModelsReleased(const std::function<void()>& action);

// Debug (`generate --debug-save-latent FILE`): the latent each image is
// decoded from is also written to FILE as a NumPy array, float32, shape
// (1, 4, h, w), in the scale the sampler works in (before the VAE's scaling
// factor). For comparing the app's latent with a reference's value by value,
// and decoding it elsewhere (docs/golden_harness.md). Empty = off.
void setDebugLatentPath(std::string path);
// Debug (`--debug-save-cond PREFIX`): what the UNet is given for the text, as NumPy
// arrays: PREFIX.cond.npy and PREFIX.uncond.npy (1, 77, dim), and on SDXL
// PREFIX.pool.npy and PREFIX.unpool.npy (1, 1280). Empty = off.
void setDebugCondPath(std::string path);

} // namespace sd