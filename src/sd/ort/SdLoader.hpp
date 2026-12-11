#pragma once
#include "SdTypes.hpp"
#include "LoraInjector.hpp"
#include "../core/LoraEntry.hpp"
#include "../../prompt/ClipTokenizer.hpp"
#include <filesystem>
#include <stop_token>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {

// Absolute path to the directory containing the running executable. Bundled
// resources (the tokenizer vocab/merges under models/) are resolved against
// this rather than the process working directory: cwd is not reliably the
// executable dir on all platforms — e.g. when running from a VirtualBox shared
// folder, where chdir into the share fails and cwd stays elsewhere. Falls back
// to the current working directory if the executable path cannot be determined.
std::filesystem::path resourceDir();

// The CLIP tokenizer of models/vocab.json and merges.txt, read once for the
// process: the runs, the token counts of the PROMPT card and of the captions.
// Throws std::runtime_error when the files cannot be read.
const ClipTokenizer& clipTokenizer();

// Whether this build runs its models on the graphics card (CUDA, DirectML):
// false for the CPU build, which has no reason to look at the card.
bool buildUsesCard();

// The LoRA injectors of a model's files, one per .onnx path. They belong to
// the model cache (ModelManager), which hands them to each load: kept across
// loads, the ONNX metadata of a file is parsed once. The weights are NOT kept:
// each load releases them when its sessions are built, and drops the injectors
// of any other model's files.
using LoraInjectors = std::unordered_map<std::string, LoraInjector>;

// loadModelConfig() is declared in SdModelConfig.hpp (included via SdTypes.hpp).

// Creates and returns a fully initialised ModelInstance for cfg.
// Loads text encoder(s), UNet, VAE decoder (and encoder), each on the device of
// the model's ExecutionPlan (ctx.plan), with a CPU copy of the UNet when the
// plan has one.
// No-LoRA path: sessions are created directly from the .onnx file path so
// ORT can memory-map the file and resolve .onnx.data natively.
// LoRA path: external-data tensor metadata is parsed once per .onnx file,
// LoRA deltas are applied to matched base weights, and the merged tensors are
// injected via SessionOptions::AddExternalInitializers before session creation.
// ORT still loads all non-patched weights natively from .onnx.data.
// The text encoders are used for a fraction of a second at the start of a run
// and then only take room on the card (about 3.3 GB on SDXL). An SDXL run
// releases them once the text is encoded (which runs: TextReuse.hpp);
// reloadTextEncoders() brings them back, with the LoRAs of the loaded model,
// before another text is encoded. Both do nothing when there is nothing to do.
// `cfg`, `modelDir` and `loras` are those the model was loaded with.
// Both loads throw LoadStopped (LoadStopped.hpp) when `stop` is triggered
// between two of their steps.
void releaseTextEncoders(GenerationContext& ctx);
void reloadTextEncoders(GenerationContext& ctx, const ModelConfig& cfg,
                        const std::string& modelDir, const std::vector<LoraEntry>& loras,
                        LoraInjectors& injectors, std::stop_token stop = {});

ModelInstance loadModels(const ModelConfig&            cfg,
                         const std::string&            modelDir,
                         const std::vector<LoraEntry>& loras,
                         LoraInjectors&                injectors,
                         std::stop_token               stop  = {});

} // namespace sd