#pragma once
#include "SdTypes.hpp"
#include "../config/AppConfig.hpp"
#include <filesystem>
#include <string>
#include <vector>

namespace sd {

// Absolute path to the directory containing the running executable. Bundled
// resources (the tokenizer vocab/merges under models/) are resolved against
// this rather than the process working directory: cwd is not reliably the
// executable dir on all platforms — e.g. when running from a VirtualBox shared
// folder, where chdir into the share fails and cwd stays elsewhere. Falls back
// to the current working directory if the executable path cannot be determined.
std::filesystem::path resourceDir();

// Forget the ONNX metadata kept per model file for LoRA injection. To call when
// a model's files are replaced on disk; never while loadModels() is running.
void dropLoraInjectors();

// loadModelConfig() is declared in SdModelConfig.hpp (included via SdTypes.hpp).

// Creates and returns a fully initialised ModelInstance for cfg.
// Loads text encoder(s), UNet (GPU + CPU fallback), and VAE decoder.
// No-LoRA path: sessions are created directly from the .onnx file path so
// ORT can memory-map the file and resolve .onnx.data natively.
// LoRA path: external-data tensor metadata is parsed once per .onnx file,
// LoRA deltas are applied to matched base weights, and the merged tensors are
// injected via SessionOptions::AddExternalInitializers before session creation.
// ORT still loads all non-patched weights natively from .onnx.data.
// The text encoders are used for a fraction of a second at the start of a run
// and then only take room on the card (about 3.3 GB on SDXL). A run that needs
// that room (SDXL with a ControlNet) releases them once the text is encoded;
// reloadTextEncoders() brings them back, with the LoRAs of the loaded model,
// before the next text is encoded. Both do nothing when there is nothing to do.
// `cfg`, `modelDir` and `loras` are those the model was loaded with.
void releaseTextEncoders(GenerationContext& ctx);
void reloadTextEncoders(GenerationContext& ctx, const ModelConfig& cfg,
                        const std::string& modelDir, const std::vector<LoraEntry>& loras);

ModelInstance loadModels(const ModelConfig&            cfg,
                         const std::string&            modelDir,
                         const std::vector<LoraEntry>& loras = {});

} // namespace sd