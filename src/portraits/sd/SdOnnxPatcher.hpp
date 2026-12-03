#pragma once
#include "SdSafetensors.hpp"
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

namespace sd {

// ── Model bundle ──────────────────────────────────────────────────────────────
// Treats an ONNX model as a single atomic unit: the graph file (.onnx) and its
// optional external-data companion (.onnx.data).

struct OnnxModelBundle {
    std::filesystem::path onnxPath;  // always present
    std::filesystem::path dataPath;  // empty iff there is no .onnx.data companion

    bool hasExternalData() const noexcept { return !dataPath.empty(); }
};

// Probes the filesystem to detect the model layout.
// Sets dataPath = onnxPath + ".data" when that companion file exists.
// Throws std::runtime_error if onnxPath itself does not exist.
OnnxModelBundle resolveBundle(const std::filesystem::path& onnxPath);

// ── External-data tensor index ────────────────────────────────────────────────
// Parsed once per .onnx file; used by the AddExternalInitializers LoRA path.

struct ExternalTensorMeta {
    std::string          onnxName;    // exact initializer name as stored in the ONNX graph
    std::vector<int64_t> shape;
    int32_t              dtype       = 0;   // 1=float32, 10=float16
};

// Key: normalised ONNX initializer name (dots/slashes → '_') for LoRA key matching.
using OnnxExternalIndex   = std::map<std::string, ExternalTensorMeta>;
using OnnxExternalIndexIt = OnnxExternalIndex::const_iterator;

struct ExternalSuffixEntry {
    OnnxExternalIndexIt it;
    size_t              suffixLen;
};
using OnnxExternalSuffixIndex = std::unordered_map<std::string, std::vector<ExternalSuffixEntry>>;

// Parses the .onnx file and returns metadata for all external-data initializers.
// Returns an empty map for a fully-inline model.
// Throws std::runtime_error on I/O or format errors.
OnnxExternalIndex parseExternalIndex(const OnnxModelBundle& bundle);

// Builds a suffix lookup table over an OnnxExternalIndex.
// Enables O(1) LoRA key matching by suffix. The returned map holds iterators
// into `index`; `index` must outlive it.
OnnxExternalSuffixIndex buildExternalSuffixIndex(const OnnxExternalIndex& index);

// ── LoRA layer types ──────────────────────────────────────────────────────────

// One LoRA layer entry: down, up, and optional alpha scalar.
struct LoraLayer {
    const SafeTensor* down  = nullptr;
    const SafeTensor* up    = nullptr;
    float             alpha = 0.0f;  // 0 → default to rank
};

// The model component a LoRA layer patches, read from the kohya key prefix.
enum class LoraComponent { TextEncoder, TextEncoder2, Unet };

// Result of grouping a SafetensorsMap into (down, up, alpha) triplets, per
// component. A layer is only ever matched against its own component's model:
// with the prefix stripped, "text_model_encoder_layers_0_mlp_fc1" exists in both
// text encoders.
struct ParsedLora {
    using Layers = std::map<std::string, LoraLayer>;  // key = base layer name (prefix stripped)
    Layers textEncoder;    // lora_te_  (SD 1.5), lora_te1_ (SDXL, CLIP-L)
    Layers textEncoder2;   // lora_te2_ (SDXL, OpenCLIP-G)
    Layers unet;           // lora_unet_

    const Layers& layersFor(LoraComponent c) const {
        switch (c) {
            case LoraComponent::TextEncoder:  return textEncoder;
            case LoraComponent::TextEncoder2: return textEncoder2;
            default:                          return unet;
        }
    }
};

// Groups safetensors keys from `lora` into ParsedLora by stripping the kohya
// prefix (lora_unet_, lora_te_, lora_te1_, lora_te2_) and suffixes
// (.lora_down.weight, etc.). UNet names go through ldmUnetKeyToDiffusers().
ParsedLora parseLoraLayers(const SafetensorsMap& lora);

// UNet layer name in the original (LDM / SGM) block naming -> the diffusers
// naming the exported UNet uses. Many SDXL LoRAs are written that way:
//   input_blocks_4_1_transformer_blocks_0_attn1_to_q
//     -> down_blocks_1_attentions_0_transformer_blocks_0_attn1_to_q
//   middle_block_1_...   -> mid_block_attentions_0_...
//   output_blocks_3_1_... -> up_blocks_1_attentions_0_...
// Only attention blocks (transformer_blocks / proj_in / proj_out) are
// translated; any other name is returned unchanged.
std::string ldmUnetKeyToDiffusers(const std::string& body);

// Computes delta = effectiveScale * (lora_up @ lora_down), entirely in fp32.
// lora_up:   [out_feat, rank]
// lora_down: [rank, in_feat]
// Returns a flat [out_feat * in_feat] vector.
std::vector<float> computeLoraDelta(const SafeTensor& up,
                                    const SafeTensor& down,
                                    float             effectiveScale);

} // namespace sd
